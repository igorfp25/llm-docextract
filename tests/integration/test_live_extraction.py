"""Live tests against the configured provider, using a synthetic invoice.

They are skipped unless ``RUN_LIVE_LLM_TESTS=1`` is set, because they need a
running Ollama server or an Anthropic API key, and they can be slow or billed.
Unlike the other tests, they read the real environment and ``.env`` file, so
the same tests run against whichever provider is configured.
"""

import os
from pathlib import Path

import pytest
from pydantic import BaseModel

from llm_docextract import (
    ExtractionRequest,
    ExtractionService,
    create_llm_client,
    get_settings,
    load_document,
)

DOCUMENT_PATH = Path(__file__).parents[1] / "fixtures" / "synthetic_invoice.pdf"

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_LLM_TESTS") != "1",
        reason="Set RUN_LIVE_LLM_TESTS=1 to run live LLM tests.",
    ),
]

GENERIC_INSTRUCTIONS = (
    "Extract the following information from this invoice: invoice number, "
    "invoice date, supplier name, currency, line item SKU, line item "
    "description, quantity, unit price, line total, subtotal, VAT rate, VAT "
    "amount and invoice total. Use these exact field names: invoice_number, "
    "invoice_date, supplier_name, currency, line_item_sku, "
    "line_item_description, quantity, unit_price, line_total, subtotal, "
    "vat_rate, vat_amount, total_amount."
)


class InvoiceLine(BaseModel):
    sku: str | None
    description: str | None
    quantity: float | None
    unit_price: float | None
    line_total: float | None


class Invoice(BaseModel):
    invoice_number: str | None
    invoice_date: str | None
    supplier_name: str | None
    currency: str | None
    lines: list[InvoiceLine]
    subtotal: float | None
    vat_amount: float | None
    total_amount: float | None


def test_generic_extraction_finds_the_invoice_values() -> None:
    document = load_document(DOCUMENT_PATH)
    request = ExtractionRequest(document=document, instructions=GENERIC_INSTRUCTIONS)

    with create_llm_client() as llm:
        result = ExtractionService(llm).extract(request)

    print(f"\n{get_settings().provider} result:\n{result.model_dump_json(indent=2)}")
    fields = {field.name: field.value for field in result.fields}

    # The page is titled TAX INVOICE, and models may answer with that title.
    assert "invoice" in result.document_type.lower()
    assert fields["invoice_number"] == "INV-2026-001"
    assert fields["invoice_date"] == "2026-08-01"
    assert fields["supplier_name"] == "Fictional Gulf Foods LLC"
    assert fields["currency"] == "AED"
    assert fields["line_item_sku"] == "SUP-WAT-330"
    assert fields["quantity"] == 24
    assert fields["unit_price"] == pytest.approx(2.50)
    assert fields["line_total"] == pytest.approx(60.00)
    assert fields["subtotal"] == pytest.approx(60.00)
    assert fields["vat_amount"] == pytest.approx(3.00)
    assert fields["total_amount"] == pytest.approx(63.00)
    # Models differ in how they write percentages.
    assert fields["vat_rate"] in (5, 5.0, 0.05, "5%")


def test_structured_extraction_returns_the_requested_shape() -> None:
    document = load_document(DOCUMENT_PATH)
    request = ExtractionRequest(
        document=document,
        instructions="Extract the invoice header, every line item and the totals.",
    )

    with create_llm_client() as llm:
        result = ExtractionService(llm).extract_structured(request, Invoice)

    print(f"\n{get_settings().provider} result:\n{result.model_dump_json(indent=2)}")
    invoice = result.data

    assert invoice.invoice_number == "INV-2026-001"
    assert invoice.invoice_date == "2026-08-01"
    assert invoice.currency == "AED"
    assert len(invoice.lines) == 1
    assert invoice.lines[0].sku == "SUP-WAT-330"
    assert invoice.lines[0].quantity == 24
    assert invoice.total_amount == pytest.approx(63.00)
    assert set(result.confidence) == set(Invoice.model_fields)
