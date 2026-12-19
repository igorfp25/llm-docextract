"""Provider-agnostic LLM document extraction for automation workflows.

Typical use from Python::

    from llm_docextract import (
        ExtractionRequest,
        ExtractionService,
        create_llm_client,
        load_document,
    )

    document = load_document("invoice.pdf")
    with create_llm_client() as llm:
        result = ExtractionService(llm).extract(
            ExtractionRequest(document=document, instructions="Extract the totals.")
        )

Workflow platforms call the ``llm-docextract`` command instead; see
`llm_docextract.cli`.
"""

import logging
from importlib.metadata import version

from llm_docextract.config import Settings, get_settings, load_settings
from llm_docextract.documents import DocumentInput, load_document
from llm_docextract.exceptions import (
    ConfigurationError,
    DocExtractError,
    DocumentError,
    DocumentLimitError,
    DocumentNotFoundError,
    DocumentProcessingError,
    ExtractionError,
    ExtractionResponseError,
    ExtractionValidationError,
    LLMConnectionError,
    LLMError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMResponseTruncatedError,
    LLMTimeoutError,
    UnsupportedDocumentError,
)
from llm_docextract.extraction import (
    ExtractedField,
    ExtractionConfidence,
    ExtractionMetadata,
    ExtractionRequest,
    ExtractionResult,
    ExtractionService,
    StructuredExtractionResult,
)
from llm_docextract.llm import LLMClient, LLMResponse, create_llm_client

__version__ = version("llm-docextract")

# A library must not configure logging; the application decides where logs go.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "ConfigurationError",
    "DocExtractError",
    "DocumentError",
    "DocumentInput",
    "DocumentLimitError",
    "DocumentNotFoundError",
    "DocumentProcessingError",
    "ExtractedField",
    "ExtractionConfidence",
    "ExtractionError",
    "ExtractionMetadata",
    "ExtractionRequest",
    "ExtractionResponseError",
    "ExtractionResult",
    "ExtractionService",
    "ExtractionValidationError",
    "LLMClient",
    "LLMConnectionError",
    "LLMError",
    "LLMRefusalError",
    "LLMRequestError",
    "LLMResponse",
    "LLMResponseError",
    "LLMResponseTruncatedError",
    "LLMTimeoutError",
    "Settings",
    "StructuredExtractionResult",
    "UnsupportedDocumentError",
    "__version__",
    "create_llm_client",
    "get_settings",
    "load_document",
    "load_settings",
]
