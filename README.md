# MaintiDoc

A multimodal document assistant for maintenance technicians. Upload a PDF,
ask a question, and inspect the cited excerpts, figures and original pages.

MaintiDoc supports multimodal PDF search and questions about an uploaded
photo. Maintenance decisions remain with authorized technicians.

## What works

- PDF text ingestion through LlamaIndex's PyMuPDF reader; figures and table
  candidates extracted with PyMuPDF and represented as LlamaIndex documents.
- BGE-M3 text embeddings and CLIP image embeddings in separate PGVector tables.
- Qwen3-VL captions with an automatic image/caption consistency filter;
  only retained captions enter the text index.
- LangChain selects passage, caption or CLIP search for the active PDF.
- A separate grounded generation call uses retrieved evidence and validates
  citation IDs. It can decline questions unsupported by that evidence.
- Streamlit PDF upload, resumable indexing, document selection, chat, source
  excerpts, image display, original-page previews and PDF download.
- Photo attachments, visual observations with Qwen3-VL, and answers confirmed
  by the selected manual or clarification when the image is ambiguous.
- Three photo-search ranking modes and a reproducible supervised adaptation
  benchmark. See [Stage 2](docs/stage2.md) for the measured results.
- FastAPI identities, document/equipment permissions and private Telegram
  questions, photographs, intervention history and ticket review.
- A LangGraph approval workflow, MCP maintenance tools and persistent tickets
  protected by content-bound approval and transactional idempotence.

## Stack

| Component | Implementation |
| --- | --- |
| Python environment | Python 3.12, uv, `.venv` |
| Document/index layer | LlamaIndex, PyMuPDF |
| Text embeddings | BAAI/bge-m3, 1024 dimensions, TEI CPU in Docker |
| Visual embeddings | OpenCLIP ViT-B-32 / laion2b_s34b_b79k, 512 dimensions, PyTorch CPU |
| Vector storage | PostgreSQL 17 + pgvector in Docker |
| Text LLM | `qwen3:4b-instruct-2507-q4_K_M` through Ollama |
| Vision LLM | `qwen3-vl:2b-instruct-q4_K_M` through Ollama |
| Agent / clients | LangChain, LangGraph / Streamlit, aiogram Telegram |
| Backend / tools | FastAPI / MCP Python SDK with local stdio transport |
| Maintenance persistence | SQLite on the shared data volume |

The connected Web client and Telegram use FastAPI. The local PDF preparation
mode calls the Python ingestion functions. See the
[integrated setup and approval guide](docs/stages3-4.md).
The [audited-extract benchmark](docs/techmanualqa.md) records the adaptation
results, provenance and remaining corpus limitations.
See the [validation record](docs/validation.md) for tested behavior and
the remaining real-account and domain-corpus checks.

## Start everything with Docker Desktop

The Compose project contains **app**, **api**, **ollama**, **embeddings** and **postgres**.
The optional **telegram** profile runs the bot after its credentials are configured.
The default Ollama service uses an NVIDIA GPU through Docker Desktop/WSL2.

One-time setup: create `.env` from `.env.example`, set `POSTGRES_PASSWORD`, then:

```powershell
docker compose up -d --build
```

The first build installs Python dependencies in the app image. Missing Qwen
models are downloaded once before the app starts. Existing models can also
be mounted read-only; see [the Docker guide](docs/docker.md).

After setup, open **Docker Desktop → Containers → maintidoc → Start** to
start the containers. Once `app` is healthy, open
**http://127.0.0.1:8501**. No separate terminal, Windows Python environment or
native Ollama application is needed for this mode.

Starting Docker Desktop alone does not start these containers automatically.
Use the group's **Stop** button when finished. PostgreSQL data, uploaded PDFs
and model caches persist across container stops.

## Native Python development — PowerShell alternative

Install Python/uv, Docker Desktop and a version of Ollama supporting the model
tags below. Run the commands from the repository directory.

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` and set a non-empty `POSTGRES_PASSWORD`. Keep that file private.
Create the database and embedding containers:

```powershell
docker compose up -d postgres embeddings
docker compose ps
docker compose logs --tail 20 embeddings
```

Wait until PostgreSQL is healthy and TEI is ready. Subsequent starts can be
performed manually using Docker Desktop's **maintidoc** group. Starting Docker
Desktop alone does not automatically start these containers.

Start Ollama and download both models once:

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull qwen3-vl:2b-instruct-q4_K_M
```

Launch the application:

```powershell
uv run streamlit run app.py
```

Open the local URL printed by Streamlit, normally **http://127.0.0.1:8501**.
Open **Ajouter un PDF**, upload `examples/maintenance_demo.pdf`, and click
**Préparer le PDF**. This small,
fictional manual is included for a reproducible demonstration; it is not a real
maintenance procedure. The first CLIP use downloads its weights.

Suggested questions:

- « Que signifie le voyant STATUS orange du MX-10 ? »
- « Quels libellés sont visibles sur le panneau de commande MX-10 ? »
- « Montre l'image du panneau de commande MX-10. »
- « Quelle est la capitale de l'Italie ? » — expected refusal.

The course PDF **Attention Is All You Need** can also be uploaded. It is not
bundled in the repository; the original paper is available on
[arXiv](https://arxiv.org/abs/1706.03762).

## Command-line use

Index a document without the web client:

```powershell
uv run python -X utf8 -m scripts.ingest_pdf examples/maintenance_demo.pdf
```

The report contains the internal `document` name, which includes a content hash.
Pass that exact name to scope the agent:

```powershell
uv run python -X utf8 -m scripts.agent "What is multi-head attention?" --document "attention is all you need.pdf"
```

The last example applies to the original paper indexed under its legacy name.
For new uploads, use the name in their indexing report. The individual scripts
used during the guided implementation remain available under `scripts/`.

## Validation

Offline tests exercise the real LangChain loop with a scripted model, citation
checks, document filters, ingestion resumption and the Streamlit UI:

```powershell
uv run python -X utf8 -m unittest discover -s tests -v
```

With services running and the maintenance demo indexed, run the live checks:

```powershell
uv run python -X utf8 -m scripts.evaluate
```

The report is saved to `data/processed/evaluation.json`. Checks cover expected
tools, source pages, selected keywords, refusal and document isolation. They do
not establish that every generated claim is correct.

## Documentation

- [Architecture and pipelines](docs/pipeline.md)
- [Understand LangChain step by step — French](docs/langchain-guide.md)
- [Technical note, requirements and limitations](docs/technical-note.md)
- [Demonstration checklist](docs/demo.md)
- [Qwen installation notes](docs/llm-setup.md)
- [Docker Desktop startup and model reuse](docs/docker.md)

Uploaded PDFs, generated artifacts, model caches and credentials are not
versioned. PostgreSQL and the TEI model cache persist in Docker volumes.
