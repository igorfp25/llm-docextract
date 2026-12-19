# Architecture

llm-docextract turns a document into validated JSON with a large language
model. This page describes how the pieces fit together and why they are built
this way.

## Overview

```mermaid
flowchart LR
    platform["Workflow platform<br/>(n8n, Power Automate, UiPath, Airflow)"]
    app["Python application"]

    subgraph package["llm_docextract"]
        cli["cli<br/>arguments, JSON output, exit codes"]
        factory["llm.create_llm_client"]
        service["extraction.ExtractionService"]
        documents["documents<br/>loading, limits, PDF rendering"]
        extraction["extraction<br/>prompts, schemas, parser"]
        guardrails["guardrails<br/>system prompt"]
        protocol["llm.LLMClient<br/>protocol"]
        adapter["AnthropicCompatibleClient<br/>+ ProviderProfile"]
    end

    anthropic[("Anthropic API")]
    ollama[("Ollama<br/>local or hosted")]

    platform -- "process, files, exit code" --> cli
    app -- "import" --> service
    cli --> documents
    cli --> factory
    cli --> service
    factory --> adapter
    service --> documents
    service --> extraction
    service --> guardrails
    service --> protocol
    adapter -. implements .-> protocol
    adapter --> anthropic
    adapter --> ollama
```

There are two entry points over one core:

- **The command** (`cli.py`) is the contract for workflow platforms. It reads
  arguments and settings, runs one extraction, prints one JSON object and
  returns an exit code.
- **The Python API** (`ExtractionService` and friends) is for applications
  that embed the extraction, such as an Airflow Python task. The command is a
  thin layer over the same API.

## Request flow

```mermaid
sequenceDiagram
    participant Caller as Command or application
    participant Service as ExtractionService
    participant Docs as documents
    participant Client as LLM client
    participant Provider

    Caller->>Docs: load_document(path)
    Docs-->>Caller: DocumentInput (type checked)
    Caller->>Service: extract or extract_structured(request, schema)
    Service->>Service: resolve the schema, build the envelope and prompt
    Service->>Docs: validate_document (size and page limits)
    Service->>Client: analyze_document(document, prompt, system prompt, schema)
    Client->>Client: build content blocks for this provider
    Client->>Provider: Messages API request
    Provider-->>Client: response
    Client->>Client: check the stop reason, map errors
    Client-->>Service: LLMResponse (text and metadata)
    Service->>Service: parse JSON and validate against the schema
    Service-->>Caller: ExtractionResult or StructuredExtractionResult
```

Everything that can be checked locally is checked before the provider is
called: the file type and size when the document is loaded, the page count,
and the validity of the output schema. A request that is bound to fail never
costs a provider call.

## Modules

| Module | Responsibility |
| --- | --- |
| `cli` | Parses arguments, loads settings, maps exceptions to exit codes and writes the JSON envelope. The only place that configures logging. |
| `config` | `Settings`, loaded from `LLM_DOCEXTRACT_*` variables and `.env`. Secrets are `SecretStr`. |
| `exceptions` | The single exception hierarchy under `DocExtractError`. |
| `documents` | `DocumentInput`, loading from disk, file type checks, size and page limits, and PDF rendering with pypdfium2. |
| `extraction` | Request and result models, prompt construction, schema handling, parsing and the service that orchestrates them. |
| `guardrails` | The system prompt that separates trusted instructions from untrusted documents. |
| `llm` | The `LLMClient` protocol, the factory and the Messages API adapter with its provider profiles. |

Dependencies point inwards. The command uses the same public functions as any
application, the service depends only on the `LLMClient` protocol, and only
the adapter imports the Anthropic SDK.

## Design decisions

### A command and a library, not a service

Every workflow platform can start a process, pass it arguments and read its
output, while far fewer can call an HTTP API with authentication and
retries. A command also needs no server to host, secure or keep running. The
same core is available as a Python API for applications that prefer to import
it. An HTTP service could be added later on top of the same API.

### One adapter, with provider profiles

Anthropic and Ollama both speak the Anthropic Messages API, so one adapter
serves both. Their differences are data in a `ProviderProfile`, not branches
in code:

- whether PDFs can be sent as documents, or must be rendered to page images;
- whether structured outputs are available;
- whether an API key is required, and the default endpoint and model;
- extra request parameters, such as turning thinking off on Ollama.

The service depends only on the `LLMClient` protocol. A provider with a
different API, such as OpenAI, would be a new adapter that implements the
protocol, plus a branch in the factory. Nothing else would change.

### Two extraction modes and an envelope

The **generic mode** lets the model decide what to extract and returns a list
of fields. It suits exploration and documents whose content is not known in
advance.

The **schema mode** returns data in the shape the caller defines. The model
must return an envelope:

```json
{
  "document_type": "invoice",
  "summary": "...",
  "data": { "...": "the caller's schema" },
  "confidence": { "<top-level property>": "high | medium | low | not_found" }
}
```

The envelope keeps the caller's schema intact while adding what every
workflow needs: the document type, a summary and a confidence per property to
route doubtful results to a person. Confidence is per top-level property to
keep the schema, and the cost of producing it, small.

Definitions in the caller's schema (`$defs`, or draft-07 `definitions`) are
moved to the envelope's root, so that references to them still resolve. Any
other reference, such as one to a URL or to a property, would point elsewhere
once the schema is wrapped, or make the validator download it. Such references
are rejected, along with missing definitions, before the provider is called.

### Validate every answer, even with structured outputs

On Anthropic, the envelope is sent as a structured output schema, which makes
the model produce matching JSON by construction. The answer is still parsed
and validated locally, for three reasons:

- Structured outputs support only part of JSON Schema. The SDK moves
  unsupported constraints, such as `minimum` or `maxLength`, into descriptions,
  so only local validation enforces them.
- An answer cut off by the token limit, or a refusal, does not match the
  schema. These are detected from the stop reason and reported as their own
  errors.
- Ollama has no structured outputs, so its answers rely on the prompt alone.

Pydantic models are validated with `model_validate`, and dict schemas with the
`jsonschema` library, using the draft that the schema declares.

### Errors grouped by what the caller should do

Workflows route on failures, so errors are grouped by the next action rather
than by where they occurred:

| Group | Meaning | Exit code |
| --- | --- | --- |
| `DocumentError` | The document cannot be used. Retrying will not help. | 2 |
| `LLMError` | The provider failed. `retryable` says whether to retry. | 3, or 4 for unusable responses |
| `ExtractionError` | The answer did not match the expected structure. | 4 |
| `ConfigurationError` | Settings or the schema are invalid. | 5 |

`retryable` mirrors the SDK's own retry policy: connection errors, timeouts,
and HTTP 408, 409, 429 and 5xx. The SDK has already retried these, with
backoff, `LLM_DOCEXTRACT_MAX_RETRIES` times before the error is raised.

### Security boundaries

- The system prompt owns the model's role and the security rules. The user
  message carries the caller's instructions inside explicit delimiters, the
  extraction rules and the response format. Documents come before the
  instructions, as Anthropic recommends.
- Documents are checked before they leave the process, and nothing derived from
  them is logged. Error messages name locations and rules, such as
  `data.total: type`, never values.
- The key and the endpoint are always passed to the SDK explicitly, so
  `ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL` in the host environment are
  ignored and cannot send documents to another endpoint or account.

See [SECURITY.md](../SECURITY.md) for the full security model.

### pypdfium2 for PDFs

PDFs are inspected and rendered with pypdfium2, a binding to PDFium, the PDF
engine of Chromium. Both have permissive licences. PyMuPDF was used before; its
AGPL-3.0 licence would have constrained how the project can be reused, for
example in closed-source enterprise work.

PDFium is not thread-safe, so a lock lets only one thread use it at a time.
Extractions can still run in parallel threads: their PDF work takes
milliseconds, while the model call takes seconds. Rendered pages are limited to
16.8 megapixels, because a PDF sets its own page size.

### Configuration with a prefix

The command runs inside someone else's environment: a workflow runner, a CI
worker, a robot. Unprefixed names such as `LOG_LEVEL` or `MODEL` collide with
that environment. With the prefix, an unrelated `LOG_LEVEL=info` cannot change
or break the settings.

## Testing strategy

- **Unit tests** cover each module through its public functions. A
  `FakeLLMClient` stands in for providers in service and command tests.
- **Adapter tests** replace the SDK client with a fake to check request
  construction, response handling and error mapping, for both provider
  profiles.
- **End-to-end tests** run the command with the real Anthropic SDK and a
  mocked HTTP transport. They check the exact requests that each provider
  receives, and the handling of real SDK responses and errors.
- **Live tests** run against the configured provider, on a synthetic invoice.
  They are opt-in with `RUN_LIVE_LLM_TESTS=1`.

An autouse fixture isolates every test except the live ones from the
developer's machine. It removes `LLM_DOCEXTRACT_*` and `ANTHROPIC_*` variables
and runs the test in an empty working directory, so no `.env` file is read.
