# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-19

First release.

### Added

- `llm-docextract` command for workflow platforms. It prints one JSON object
  on standard output and returns an exit code for each error category, with a
  `retryable` hint for provider errors.
- Python API: `load_document`, `create_llm_client` and `ExtractionService`.
  The service has a generic mode, where the model chooses the fields, and a
  schema mode, which takes a JSON Schema or a pydantic model.
- Schema mode returns the caller's data with a confidence value for each
  top-level property. On Anthropic, the schema is enforced with structured
  outputs; every provider's answer is also validated locally.
- Providers: Anthropic, and Ollama (local or hosted) through its
  Anthropic-compatible API. Provider differences are described by profiles.
- Document checks before any provider call: file size, PDF page count,
  content that matches the file type, and password-protected PDFs.
- PDF rendering with pypdfium2 for providers without native PDF support.
- One exception hierarchy under `DocExtractError`. Errors carry `retryable`,
  `status_code` (provider rejections) and `raw_response` (model output).
- Settings from `LLM_DOCEXTRACT_*` environment variables or a `.env` file.
- Response metadata: provider, model, stop reason, token usage, request ID
  and duration.
- Tests with full line and branch coverage, including end-to-end tests that
  drive the real Anthropic SDK through a mocked HTTP transport, and opt-in
  live tests.
- CI on Linux and Windows: linting, formatting, strict type checking and tests.
