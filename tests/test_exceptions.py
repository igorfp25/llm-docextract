"""Tests for the exception hierarchy and retry hints."""

import pytest

from llm_docextract import exceptions as errors

PACKAGE_ERRORS = sorted(
    (
        value
        for value in vars(errors).values()
        if isinstance(value, type)
        and issubclass(value, Exception)
        and value.__module__ == errors.__name__
    ),
    key=lambda error_type: error_type.__name__,
)


@pytest.mark.parametrize("error_type", PACKAGE_ERRORS, ids=lambda t: t.__name__)
def test_every_error_derives_from_the_package_root(
    error_type: type[Exception],
) -> None:
    assert issubclass(error_type, errors.DocExtractError)


def test_configuration_error_is_a_value_error() -> None:
    assert issubclass(errors.ConfigurationError, ValueError)


@pytest.mark.parametrize(
    ("status_code", "retryable"),
    [
        (400, False),
        (401, False),
        (403, False),
        (404, False),
        (408, True),
        (409, True),
        (429, True),
        (500, True),
        (503, True),
        (529, True),
    ],
)
def test_request_errors_are_retryable_for_transient_statuses(
    status_code: int,
    retryable: bool,
) -> None:
    error = errors.LLMRequestError("Rejected.", status_code=status_code)

    assert error.status_code == status_code
    assert error.retryable is retryable


@pytest.mark.parametrize(
    "error",
    [errors.LLMConnectionError("Down."), errors.LLMTimeoutError("Slow.")],
    ids=type,
)
def test_connection_errors_are_retryable(error: errors.DocExtractError) -> None:
    assert error.retryable


@pytest.mark.parametrize(
    "error",
    [
        errors.ConfigurationError("Bad setting."),
        errors.DocumentLimitError("Too large."),
        errors.LLMResponseTruncatedError("Cut off."),
        errors.LLMRefusalError("Declined."),
        errors.ExtractionResponseError("Not JSON.", raw_response="{"),
    ],
    ids=type,
)
def test_other_errors_are_not_retryable(error: errors.DocExtractError) -> None:
    assert not error.retryable


def test_extraction_errors_keep_model_output_out_of_the_message() -> None:
    error = errors.ExtractionValidationError(
        "The data does not match the schema.",
        raw_response='{"iban": "GB00-SECRET"}',
        errors=("data.iban: type",),
    )

    assert error.raw_response == '{"iban": "GB00-SECRET"}'
    assert error.errors == ("data.iban: type",)
    assert "SECRET" not in str(error)


def test_validation_errors_default_to_no_details() -> None:
    error = errors.ExtractionValidationError("Invalid.", raw_response="{}")

    assert error.errors == ()
