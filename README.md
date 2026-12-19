# llm-docextract

[![CI](https://github.com/igorfp25/llm-docextract/actions/workflows/ci.yml/badge.svg)](https://github.com/igorfp25/llm-docextract/actions/workflows/ci.yml)

Extract structured data from PDFs and images with a large language model, and
get validated JSON back. Use it as a command that any automation platform can
call, or as a typed Python library.

- **Two extraction modes.** Let the model list what it finds, or give it a JSON
  Schema (or a pydantic model) and get data in exactly that shape, with a
  confidence value for each property.
- **Provider-agnostic.** Works with Anthropic and with Ollama, locally or
  hosted. Each provider gets the input format it handles best.
- **Built for workflows.** One JSON object on standard output, an exit code for
  each kind of failure, and a hint for whether a retry can help.
- **Safe by default.** Documents are checked before they are sent anywhere,
  prompt injection is mitigated, and logs never contain document content or
  secrets.
- **Typed and tested.** Strict type checking, full test coverage, and CI on
  Linux and Windows.

```console
$ llm-docextract invoice.pdf --schema examples/invoice.schema.json
{"status": "success", "result": {"document_type": "invoice", "summary": "Invoice INV-2026-001 ...", "data": {"invoice_number": "INV-2026-001", ...}, "confidence": {"invoice_number": "high", ...}}, "metadata": {...}}
```

## Contents

- [Quick start](#quick-start)
- [Using the command](#using-the-command)
- [The command-line contract](#the-command-line-contract)
- [Calling it from a workflow platform](#calling-it-from-a-workflow-platform)
- [Using it from Python](#using-it-from-python)
- [Configuration](#configuration)
- [Providers](#providers)
- [Security](#security)
- [Development](#development)
- [Project layout](#project-layout)

## Quick start

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.14 if
it is missing.

```sh
git clone https://github.com/igorfp25/llm-docextract.git
cd llm-docextract
uv sync
cp .env.example .env
```

Then choose a provider in `.env`:

- **Ollama, on your machine** (the default). Install [Ollama](https://ollama.com),
  then pull a model that accepts images: `ollama pull qwen3.5:4b`. Documents
  never leave your machine. For documents longer than a page, most machines
  need a larger context length in Ollama: see
  [Running models with Ollama](#running-models-with-ollama).
- **Anthropic.** Set:

  ```sh
  LLM_DOCEXTRACT_PROVIDER=anthropic
  LLM_DOCEXTRACT_MODEL=claude-haiku-5-5
  LLM_DOCEXTRACT_API_KEY=sk-ant-...
  ```

Run it on the synthetic invoice that ships with the tests:

```sh
uv run llm-docextract tests/fixtures/synthetic_invoice.pdf
```

To call the command from anywhere, without `uv run`, install it once from the
clone:

```sh
uv tool install .
```

This puts `llm-docextract` in uv's tool directory (`~/.local/bin`, or
`%USERPROFILE%\.local\bin` on Windows). Rerun it with `--reinstall` after
pulling changes.

## Using the command

```text
llm-docextract DOCUMENT [--instructions TEXT | --instructions-file PATH]
               [--schema PATH] [--output PATH] [--env-file PATH]
```

| Argument | Purpose |
| --- | --- |
| `DOCUMENT` | The PDF, PNG, JPEG or WebP file to process. |
| `--instructions TEXT` | What to extract, in plain language. There is a sensible default. |
| `--instructions-file PATH` | The same, read from a UTF-8 text file. |
| `--schema PATH` | A JSON Schema file that describes the data to return. Without it, the model chooses the fields. |
| `--output PATH` | Also write the JSON result to this file, indented and in UTF-8. |
| `--env-file PATH` | Read settings from this file instead of `./.env`. |

**Generic mode.** The model identifies the document and lists every value it
finds:

```sh
llm-docextract contract.pdf --instructions "Extract the parties, the start date and the notice period."
```

```json
{
  "status": "success",
  "result": {
    "document_type": "contract",
    "summary": "Service agreement between two companies.",
    "fields": [
      { "name": "start_date", "value": "2026-01-01", "data_type": "date", "confidence": "high" },
      { "name": "notice_period_days", "value": 90, "data_type": "number", "confidence": "medium" }
    ]
  },
  "metadata": { "provider": "ollama", "model": "qwen3.5:4b", "...": "..." }
}
```

**Schema mode.** You decide the shape. The result's `data` follows your schema,
and `confidence` rates each top-level property as `high`, `medium`, `low` or
`not_found`:

```sh
llm-docextract invoice.pdf --schema examples/invoice.schema.json --output result.json
```

See [`examples/invoice.schema.json`](examples/invoice.schema.json) and the
complete result in [`examples/invoice.result.json`](examples/invoice.result.json).
Its token counts and timings are illustrative.

Tips for schemas:

- Allow `null` (`"type": ["string", "null"]`) for values that may be missing,
  so that the model is never pushed to invent one.
- Use `description` to say what a property means and how to format it.
- List every property of an object. On Anthropic, an object without declared
  properties can only come back empty.
- Put shared parts under `$defs` and point to them with
  `"$ref": "#/$defs/Name"`. References to URLs or to other parts of the schema
  are rejected before the provider is called.

## The command-line contract

The command uses only what every platform supports: a process with arguments,
environment variables, files, standard output and the exit code.

**Standard output** receives exactly one JSON object, on one line, both on
success and on failure; only `--help` and `--version` print plain text.
Non-ASCII characters are escaped, so the output reads the same under any
console code page. The examples here are formatted for reading.

```json
{ "status": "success", "result": { "...": "..." }, "metadata": { "...": "..." } }
```

```json
{
  "status": "error",
  "error": {
    "category": "provider",
    "type": "LLMConnectionError",
    "message": "Could not connect to the 'ollama' provider.",
    "retryable": true
  }
}
```

`metadata` records the provider, the model, why the model stopped, the input
and output tokens, the provider's request ID and the duration in milliseconds.

**Exit codes** let a platform branch without parsing anything:

| Code | `error.category` | Meaning | Typical handling |
| --- | --- | --- | --- |
| 0 | | Success. | Continue with `result`. |
| 1 | `internal` | Unexpected error. Details are on standard error. | Alert a developer. |
| 2 | `usage`, `document` | Invalid arguments, or a document that cannot be used: missing, unsupported, mislabelled, over a limit, unreadable or password-protected. | Fix the call, or send the document to manual review. |
| 3 | `provider` | The provider could not be reached or rejected the request. | Retry later if `retryable` is `true`. |
| 4 | `model_output` | The model's answer was unusable: not JSON, the wrong shape, cut off or refused. | Retry once, or send to manual review. |
| 5 | `configuration` | Invalid settings or an invalid schema. | Fix the configuration. |

**Standard error** receives logs, at `LLM_DOCEXTRACT_LOG_LEVEL`. They never
contain document content, extracted values or secrets.

**`--output`** writes the same JSON object to a file, for platforms that handle
files more easily than standard output. It is written on failure too.

## Calling it from a workflow platform

Install the command on the machine or container where the platform runs its
steps. Pass the paths of the document and the schema, and read the result from
standard output or from the `--output` file. Configure the provider with
`LLM_DOCEXTRACT_*` environment variables, or with `--env-file` and an absolute
path, because the working directory of a workflow step is often unpredictable.

> **Security:** never insert untrusted text, such as an attachment's file name,
> into a command line. Save incoming files under names your workflow generates.
> See [SECURITY.md](SECURITY.md).

**n8n.** Use an **Execute Command** node, and parse its output in a **Code**
node with `JSON.parse($json.stdout)`. n8n fails the node when a command exits
with a non-zero code, and then keeps only standard error. End the command with
`|| true` to keep the JSON of a failed run, and branch on its `status` instead
of the exit code. Since n8n 2.0 the node is disabled by default, and
enabling it requires the `NODES_EXCLUDE` environment variable, so check with
whoever runs your n8n instance first.

```sh
llm-docextract /data/inbox/invoice-0001.pdf --schema /data/schemas/invoice.schema.json --env-file /data/config/docextract.env || true
```

**Power Automate Desktop.** Use the **Run DOS command** action. Branch on
`%CommandExitCode%`, then turn `%CommandOutput%` into an object with
**Convert JSON to custom object**. Give the full path of the command
(`uv tool dir --bin` shows its folder), because the robot's account may not
have it on its `PATH`:

```bat
"C:\Users\robot\.local\bin\llm-docextract.exe" "C:\Invoices\invoice-0001.pdf" --schema "C:\Schemas\invoice.schema.json"
```

**UiPath.** Pass `--output`, then read the file with **Read Text File** and
parse it with **Deserialize JSON**. Run the command with an activity that waits
for the process to finish, such as **Invoke Power Shell**.

**Apache Airflow.** A `BashOperator` pushes the last line of standard output to
XCom, so the result arrives as one JSON string. A non-zero exit code fails the
task.

```python
from airflow.providers.standard.operators.bash import BashOperator

extract_invoice = BashOperator(
    task_id="extract_invoice",
    bash_command=(
        "llm-docextract /data/inbox/invoice-0001.pdf "
        "--schema /opt/schemas/invoice.schema.json"
    ),
    env={
        "LLM_DOCEXTRACT_PROVIDER": "anthropic",
        "LLM_DOCEXTRACT_MODEL": "claude-haiku-5-5",
    },
    append_env=True,  # keep the worker's environment, including the API key
)
```

When the package is installed in the Airflow environment, a Python task can
also call the library directly, as shown next.

## Using it from Python

```python
from pydantic import BaseModel

from llm_docextract import (
    ExtractionRequest,
    ExtractionService,
    create_llm_client,
    load_document,
)


class Invoice(BaseModel):
    invoice_number: str | None
    supplier_name: str | None
    total_amount: float | None


document = load_document("invoice.pdf")
request = ExtractionRequest(
    document=document,
    instructions="Extract the invoice number, the supplier and the total.",
)

with create_llm_client() as llm:  # settings come from the environment and .env
    service = ExtractionService(llm)
    result = service.extract_structured(request, Invoice)

print(result.data.total_amount)  # result.data is a validated Invoice
print(result.confidence["total_amount"])  # "high", an ExtractionConfidence
print(result.metadata.output_tokens)
```

- `service.extract(request)` runs the generic mode.
- `extract_structured` also accepts a JSON Schema dict; `data` is then a dict.
- `DocumentInput(content=..., filename=..., mime_type=...)` builds a document
  from bytes, for example an e-mail attachment, without touching the disk.
- `Settings(...)` configures everything in code. Explicit values take
  precedence over environment variables. Pass it to `create_llm_client` and to
  `ExtractionService`.

Every error derives from `DocExtractError`, grouped by what to do next:

```python
from llm_docextract import DocumentError, ExtractionError, LLMError

try:
    result = service.extract_structured(request, Invoice)
except DocumentError:
    ...  # unusable document: send it to manual review
except LLMError as error:
    ...  # provider problem: retry later if error.retryable
except ExtractionError as error:
    ...  # unusable answer: error.raw_response holds the model output
```

## Configuration

Settings come from environment variables, then from a `.env` file, then from
the defaults. All names start with `LLM_DOCEXTRACT_`, so they cannot clash with
the environment of the platform that runs the command.

Save a `.env` file as UTF-8. Windows PowerShell 5.1 writes UTF-16 by default
with `>` and `Out-File`, so pass `-Encoding utf8` to `Out-File` or
`Set-Content` there.

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_DOCEXTRACT_PROVIDER` | `ollama` | `anthropic` or `ollama`. |
| `LLM_DOCEXTRACT_MODEL` | Ollama: `qwen3.5:4b` | Model name. Required for Anthropic, for example `claude-haiku-5-5`. |
| `LLM_DOCEXTRACT_BASE_URL` | The provider's | Endpoint, for example a proxy, or `https://ollama.com` for hosted Ollama. |
| `LLM_DOCEXTRACT_API_KEY` | | Required for Anthropic and for hosted Ollama. |
| `LLM_DOCEXTRACT_REQUEST_TIMEOUT` | `300` | Seconds to wait for a response. Raise it for local models on a CPU. |
| `LLM_DOCEXTRACT_MAX_RETRIES` | `3` | Retries, with backoff, for connection errors, rate limits and server errors. |
| `LLM_DOCEXTRACT_MAX_OUTPUT_TOKENS` | `16000` | Upper bound on the model's output, thinking included. |
| `LLM_DOCEXTRACT_MAX_DOCUMENT_SIZE_MB` | `20` | Largest accepted document. |
| `LLM_DOCEXTRACT_MAX_PDF_PAGES` | `50` | Most pages accepted in a PDF. |
| `LLM_DOCEXTRACT_PDF_RENDER_SCALE` | `2.0` | Zoom for rendering PDF pages for Ollama; 1.0 is 72 DPI, the maximum is 4. Very large pages are rendered at a lower scale, to stay within 16.8 megapixels. |
| `LLM_DOCEXTRACT_LOG_LEVEL` | `WARNING` | Log level of the command, on standard error. |

Current Claude models think before they answer, and thinking counts toward
`LLM_DOCEXTRACT_MAX_OUTPUT_TOKENS`. If answers are cut off (exit code 4,
`LLMResponseTruncatedError`), raise the limit. You pay only for the tokens the
model actually produces.

## Providers

Both providers are reached through the Anthropic Messages API. Ollama offers a
compatible endpoint, so one adapter serves both. Their differences live in
[provider profiles](src/llm_docextract/llm/providers/profiles.py).

| | Anthropic | Ollama |
| --- | --- | --- |
| PDF input | Sent as a PDF; Claude reads the text and the page images. | Each page is rendered to an image. |
| Schema mode | Enforced with structured outputs, then validated locally. | Described in the prompt, then validated locally. |
| API key | Required. | Not needed locally; required for `https://ollama.com`. |
| Default endpoint | `https://api.anthropic.com` | `http://localhost:11434` |
| Thinking | The model's default. | Turned off, so the output budget goes to the answer. |
| Temperature | Not sent: current Claude models reject sampling parameters. | 0, so the model gives its most likely answer. |

### Running models with Ollama

- **Use a model that accepts images.** Documents reach Ollama models as page
  images.
- **Raise the context length for longer documents.** On machines with less
  than 24 GiB of VRAM, Ollama gives each model a 4,096-token context window by
  default. The one-page test invoice needs about 3,400 tokens for the page
  image, the prompt and the answer, and each further page adds about 2,000.
  A request that does not fit fails with exit code 3 and a message that it
  exceeds the available context size. Move the context length slider in the
  Ollama app's settings to 16k or more, or start the server with
  `OLLAMA_CONTEXT_LENGTH` set, then check the CONTEXT column of `ollama ps`.
- **Allow time on a CPU.** Without a suitable GPU, a small model can take
  several minutes per page. Raise `LLM_DOCEXTRACT_REQUEST_TIMEOUT`, for
  example to `900`, and keep `LLM_DOCEXTRACT_MAX_RETRIES` low, because a
  request that timed out is sent again from the start.

Small local models are private and free to run, but less accurate than Claude
on complex documents; the confidence values and the validation help you notice.

## Security

Documents and model answers are both treated as untrusted. Documents are
checked before anything is sent, a system prompt guards against instructions
hidden in documents, and every answer is validated before it is returned.
Validation guarantees the shape of the data, not its truth, so check extracted
values against your business rules before acting on them.

[SECURITY.md](SECURITY.md) describes the security model and how to report a
vulnerability.

## Development

```sh
uv sync                     # install the project and the development tools
uv run ruff check           # lint
uv run ruff format --check  # formatting
uv run mypy                 # strict type checking
uv run pytest --cov         # tests, with line and branch coverage
```

The tests never read your environment or your `.env` file, and they never
contact a provider. The end-to-end tests run the real Anthropic SDK against a
mocked HTTP transport, to check the exact requests each provider receives.

Live tests run against the provider configured in your `.env`. They are opt-in,
because they need a running Ollama server or a paid API key:

```sh
RUN_LIVE_LLM_TESTS=1 uv run pytest -m live -s
```

In PowerShell, set the variable first: `$env:RUN_LIVE_LLM_TESTS = "1"`.

To run the same checks before every commit, install
[pre-commit](https://pre-commit.com) once with `uv tool install pre-commit`,
then run `pre-commit install` in the clone.

## Project layout

```text
src/llm_docextract/
├── cli.py          # the command: arguments, JSON output, exit codes
├── config.py       # settings from LLM_DOCEXTRACT_* variables and .env
├── exceptions.py   # one hierarchy, grouped by what the caller should do
├── documents/      # loading, limit checks and PDF rendering
├── extraction/     # models, prompts, schemas, parsing and the service
├── guardrails/     # the system prompt that sets the trust boundary
└── llm/            # the client protocol, the factory and the adapter
tests/              # unit, command and end-to-end tests, and live tests
examples/           # a sample schema and result
```

[docs/architecture.md](docs/architecture.md) explains the design and the
decisions behind it.

## License

[MIT](LICENSE)
