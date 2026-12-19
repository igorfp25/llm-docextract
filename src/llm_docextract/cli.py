"""Command-line entry point for workflow and automation platforms.

The command is the integration contract for platforms such as n8n, Power
Automate, UiPath or Airflow. It relies only on what every platform supports:
starting a process with arguments, environment variables, files, standard
output and the exit code.

Usage::

    llm-docextract DOCUMENT [--instructions TEXT | --instructions-file PATH]
                   [--schema PATH] [--output PATH] [--env-file PATH]

Standard output receives exactly one JSON object, on a single line, on success
and on failure. Some platforms keep only the last line of output, such as
Airflow's BashOperator for XCom. The line is ASCII-only (other characters are
escaped), so it decodes the same way under any console code page. Logs go to
standard error and never contain document content or secrets.

Exit codes:
    0: Success.
    1: Unexpected error.
    2: The arguments or the document are invalid.
    3: The LLM provider failed or rejected the request.
    4: The model output was unusable.
    5: The configuration or the output schema is invalid.
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, NoReturn

from pydantic import BaseModel

from llm_docextract import __version__
from llm_docextract.config import load_settings
from llm_docextract.documents import load_document
from llm_docextract.exceptions import (
    ConfigurationError,
    DocExtractError,
    DocumentError,
    ExtractionError,
    LLMError,
    LLMResponseError,
)
from llm_docextract.extraction import ExtractionRequest, ExtractionService
from llm_docextract.llm import create_llm_client

EXIT_SUCCESS: Final = 0
EXIT_UNEXPECTED_ERROR: Final = 1
EXIT_INVALID_INPUT: Final = 2
EXIT_PROVIDER_ERROR: Final = 3
EXIT_MODEL_OUTPUT_ERROR: Final = 4
EXIT_CONFIGURATION_ERROR: Final = 5

DEFAULT_GENERIC_INSTRUCTIONS: Final = (
    "Identify the document type, summarize the document and extract all "
    "relevant information."
)
DEFAULT_STRUCTURED_INSTRUCTIONS: Final = (
    "Extract the information described by the output schema."
)

_PACKAGE_LOGGER: Final = "llm_docextract"
_LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(name)s: %(message)s"

logger = logging.getLogger(__name__)


class UsageError(DocExtractError):
    """Raised when the command-line arguments are invalid."""


# Checked in order, so subclasses must precede their base classes.
_ERROR_CATEGORIES: Final[tuple[tuple[type[DocExtractError], str, int], ...]] = (
    (UsageError, "usage", EXIT_INVALID_INPUT),
    (DocumentError, "document", EXIT_INVALID_INPUT),
    (ConfigurationError, "configuration", EXIT_CONFIGURATION_ERROR),
    (LLMResponseError, "model_output", EXIT_MODEL_OUTPUT_ERROR),
    (ExtractionError, "model_output", EXIT_MODEL_OUTPUT_ERROR),
    (LLMError, "provider", EXIT_PROVIDER_ERROR),
)


class _ArgumentParser(argparse.ArgumentParser):
    """Argument parser that raises `UsageError` instead of exiting.

    The default parser prints the usage text and exits, which would break the
    promise of one JSON object on standard output.
    """

    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its exit code.

    Args:
        argv: Command-line arguments without the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    package_logger = logging.getLogger(_PACKAGE_LOGGER)
    previous_level = package_logger.level
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    package_logger.addHandler(handler)
    # Until the settings are loaded, report warnings and errors only.
    package_logger.setLevel(logging.WARNING)

    output_path: Path | None = None
    try:
        try:
            args = _build_parser().parse_args(argv)
            output_path = args.output
            envelope = _run(args)
            exit_code = EXIT_SUCCESS
        except Exception as exc:
            # Every failure, expected or not, still produces a JSON envelope.
            envelope, exit_code = _error_envelope(exc)

        return _emit(envelope, exit_code, output_path)

    finally:
        package_logger.removeHandler(handler)
        package_logger.setLevel(previous_level)


def _build_parser() -> argparse.ArgumentParser:
    """Define the command-line arguments."""
    parser = _ArgumentParser(
        prog="llm-docextract",
        description=(
            "Extract information from a PDF or image with an LLM and print the "
            "result as one JSON object."
        ),
        epilog=(
            "Settings are read from LLM_DOCEXTRACT_* environment variables and "
            "a .env file. Exit codes: 0 success, 1 unexpected error, 2 invalid "
            "arguments or document, 3 provider error, 4 unusable model output, "
            "5 invalid configuration or schema."
        ),
    )
    parser.add_argument(
        "document",
        type=Path,
        help="PDF, PNG, JPEG or WebP file to process.",
    )

    instructions = parser.add_mutually_exclusive_group()
    instructions.add_argument(
        "--instructions",
        metavar="TEXT",
        help="what to extract, in plain language",
    )
    instructions.add_argument(
        "--instructions-file",
        type=Path,
        metavar="PATH",
        help="UTF-8 text file with the instructions",
    )

    parser.add_argument(
        "--schema",
        type=Path,
        metavar="PATH",
        help=(
            "JSON Schema file that describes the data to return; without it, "
            "the model chooses the fields"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        help="also write the JSON result to this file (UTF-8)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        metavar="PATH",
        help="read settings from this file instead of ./.env",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _run(args: argparse.Namespace) -> dict[str, Any]:
    """Run one extraction and return the success envelope."""
    output_schema = _read_schema(args.schema) if args.schema else None
    instructions = _resolve_instructions(args, structured=output_schema is not None)

    # Fail before calling the provider rather than after paying for the call.
    if args.output is not None and not args.output.parent.is_dir():
        raise UsageError(f"The output directory does not exist: {args.output.parent}")

    if args.env_file is not None and not args.env_file.is_file():
        raise UsageError(f"The environment file was not found: {args.env_file}")

    settings = load_settings(args.env_file if args.env_file is not None else ".env")
    logging.getLogger(_PACKAGE_LOGGER).setLevel(settings.log_level)

    document = load_document(
        args.document,
        max_size_bytes=settings.max_document_size_bytes,
    )
    request = ExtractionRequest(document=document, instructions=instructions)

    result: BaseModel
    with create_llm_client(settings) as llm:
        service = ExtractionService(llm, settings=settings)
        if output_schema is None:
            result = service.extract(request)
        else:
            result = service.extract_structured(request, output_schema)

    payload = result.model_dump(mode="json")
    metadata = payload.pop("metadata")
    return {"status": "success", "result": payload, "metadata": metadata}


def _resolve_instructions(args: argparse.Namespace, *, structured: bool) -> str:
    """Return the instructions from the arguments, or the default ones."""
    if args.instructions_file is not None:
        instructions = _read_text(args.instructions_file, "instructions file")
    elif args.instructions is not None:
        instructions = args.instructions
    elif structured:
        return DEFAULT_STRUCTURED_INSTRUCTIONS
    else:
        return DEFAULT_GENERIC_INSTRUCTIONS

    if not instructions.strip():
        raise UsageError("The extraction instructions cannot be empty.")

    return str(instructions)


def _read_schema(path: Path) -> dict[str, Any]:
    """Read a JSON Schema file; the service checks the schema itself."""
    text = _read_text(path, "schema file")

    try:
        schema = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UsageError(
            f"The schema file is not valid JSON: {path} "
            f"(line {exc.lineno}, column {exc.colno})"
        ) from exc

    if not isinstance(schema, dict):
        raise UsageError(f"The schema file must contain a JSON object: {path}")

    return schema


def _read_text(path: Path, description: str) -> str:
    """Read a UTF-8 text file given on the command line."""
    try:
        # utf-8-sig also accepts the byte-order mark some Windows tools write.
        return path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise UsageError(f"The {description} was not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise UsageError(
            f"Could not read the {description} as UTF-8 text: {path}"
        ) from exc


def _error_envelope(exc: Exception) -> tuple[dict[str, Any], int]:
    """Describe an error as a JSON envelope and choose the exit code."""
    for error_type, category, exit_code in _ERROR_CATEGORIES:
        if isinstance(exc, error_type):
            # Package error messages never contain document content.
            logger.error("%s: %s", type(exc).__name__, exc)
            return _error(category, exc, str(exc), exc.retryable), exit_code

    # Unexpected errors may carry anything in their message, so only the
    # traceback on standard error has the details.
    logger.exception("Unexpected error")
    message = "An unexpected error occurred. Details are in the logs on stderr."
    return _error("internal", exc, message, False), EXIT_UNEXPECTED_ERROR


def _error(
    category: str,
    exc: Exception,
    message: str,
    retryable: bool,
) -> dict[str, Any]:
    """Build an error envelope."""
    return {
        "status": "error",
        "error": {
            "category": category,
            "type": type(exc).__name__,
            "message": message,
            "retryable": retryable,
        },
    }


def _emit(envelope: dict[str, Any], exit_code: int, output_path: Path | None) -> int:
    """Write the envelope to the output file, if any, and to standard output."""
    if output_path is not None:
        try:
            output_path.write_text(
                json.dumps(envelope, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError:
            failure = UsageError(f"Could not write the output file: {output_path}")
            if exit_code == EXIT_SUCCESS:
                envelope, exit_code = _error_envelope(failure)
            else:
                # Keep the original error: it explains more than this one.
                logger.error("%s", failure)

    print(json.dumps(envelope, ensure_ascii=True))
    return exit_code
