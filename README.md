# DocMind — Production-style RAG service

Upload PDFs / text / markdown, then ask questions and get **grounded answers with citations**.
Built with FastAPI, LangChain (LCEL), HuggingFace embeddings, Chroma, and a pluggable LLM
(Ollama local, HuggingFace Inference, or Anthropic). Includes a browser chat UI, a REST API with
Swagger docs, tests, an evaluation harness, Docker and CI.

**More docs:** [Project guide — what & why](docs/PROJECT_GUIDE.md) · [Code flow walkthrough](docs/CODE_FLOW.md)

## Table of contents
1. [How it works (code flow)](#1-how-it-works-code-flow)
2. [Project layout](#2-project-layout)
3. [Setup, step by step](#3-setup-step-by-step)
4. [Run it](#4-run-it)
5. [Try it (upload + ask)](#5-try-it-upload--ask)
6. [Configuration](#6-configuration)
7. [Tests, lint, evaluation](#7-tests-lint-evaluation)
8. [Run with Docker](#8-run-with-docker)
9. [Troubleshooting](#9-troubleshooting)
10. [Engineering decisions](#10-engineering-decisions)
11. [Roadmap](#11-roadmap)

---

## 1. How it works (code flow)

### Startup
```
uvicorn docmind.api:app_factory --factory
        │
        ▼
api.app_factory() ─► create_app()
        │   lifespan startup:
        ▼
_build_default_service(settings)                     (api.py)
   ├─ providers.build_embeddings()  → HuggingFace sentence-transformers (downloads on 1st run)
   ├─ providers.build_vectorstore() → Chroma, persisted in ./data/chroma
   ├─ providers.build_llm()         → Ollama | HuggingFace | Anthropic (DOCMIND_LLM_PROVIDER)
   └─ RAGService(store, llm, settings)                (rag.py)  → stored in app.state.service
```
Settings come from `config.py` (env vars prefixed `DOCMIND_`, or `.env`).

### Flow 1 — Upload a document: `POST /documents`
```
client ─► api.upload()
            1. require_key         check X-API-Key (only if DOCMIND_API_KEY is set)
            2. validate            extension in {.pdf,.txt,.md}, size ≤ max_upload_mb, sanitised filename
            3. ingest.load_file()  PDF → one Document per page (pypdf) | text/md → one Document
            4. RAGService.ingest()
                 ├─ ingest.split_documents()   RecursiveCharacterTextSplitter (chunk_size/overlap)
                 ├─ ingest.chunk_ids()         sha256 IDs → re-upload is idempotent (no duplicates)
                 └─ store.add_documents()      embed each chunk + save in Chroma
            ◄─ {"filename": "...", "chunks_indexed": N}
```

### Flow 2 — Ask a question: `POST /ask` (or `/ask/stream`)
```
client ─► api.ask()
            1. require_key
            2. RAGService.ask()
                 ├─ retrieve()         embed question → Chroma similarity_search (top_k)
                 ├─ no chunks found?   return "I don't know…" WITHOUT calling the LLM
                 ├─ format_context()   number chunks [1], [2]… with source + page
                 ├─ chain              PROMPT | llm | StrOutputParser   (LCEL)
                 │                     (system prompt: answer only from <context>, cite [n],
                 │                      treat context as untrusted)
                 └─ to_sources()       build citation list (source, page, 200-char snippet)
            ◄─ {"answer": "... [1]", "sources": [...], "latency_ms": 840}
```
`/ask/stream` runs the same steps but streams Server-Sent Events with JSON payloads:
`event: sources` (once), `event: token` (many), `event: error` (if generation fails), then
`event: done`. The browser UI at `/` uses this endpoint.

### Every request
A middleware adds/propagates an `x-request-id` header and logs method, path, status and latency.

---

## 2. Project layout

```
src/docmind/
  config.py      Settings (env-driven, 12-factor)
  providers.py   Factories: build_llm / build_embeddings / build_vectorstore
  ingest.py      load_file, split_documents, chunk_ids
  rag.py         RAGService: ingest, retrieve, ask, astream + the prompt
  api.py         FastAPI app: /, /health, /documents, /ask, /ask/stream
  static/index.html   Browser chat UI (upload, streaming answers, source citations)
tests/           pytest suite using fakes (no network / GPU)
eval/            run_eval.py + dataset.jsonl + sample_handbook.md (quality gate)
docs/            PROJECT_GUIDE.md (what & why), CODE_FLOW.md (code walkthrough)
Dockerfile, docker-compose.yml, .github/workflows/ci.yml, .env.example
```

---

## 3. Setup, step by step

**Prerequisites**
- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/) (`brew install uv` or `pip install uv`)
- [Ollama](https://ollama.com/download) — only if you use the default local LLM
- ~1 GB free disk for the embedding model + Ollama model

**Step 1 — Enter the project**
```bash
cd docmind
```

**Step 2 — Create a virtualenv and install dependencies**
```bash
uv venv
uv pip install -e ".[dev]"
# Using Anthropic as the LLM? Also install its extra:
# uv pip install -e ".[dev,anthropic]"
```

**Step 3 — Create your config file**
```bash
cp .env.example .env
```
The defaults work out of the box with Ollama. To use another provider, edit `.env`
(see [Configuration](#6-configuration)).

**Step 4 — Get an LLM (pick ONE)**

| Option | What to do |
|---|---|
| **Ollama (default, free, local)** | `ollama pull llama3.2` — then make sure Ollama is running (`ollama serve`, or the desktop app) |
| **Anthropic** | In `.env`: `DOCMIND_LLM_PROVIDER=anthropic`, `DOCMIND_LLM_MODEL=<model id>`, `DOCMIND_ANTHROPIC_API_KEY=...` |
| **HuggingFace Inference** | In `.env`: `DOCMIND_LLM_PROVIDER=huggingface`, `DOCMIND_LLM_MODEL=<repo id>`, `DOCMIND_HF_API_TOKEN=...` |

**Step 5 — (Optional) Verify the install**
```bash
.venv/bin/pytest -q          # should pass in a few seconds, no network needed
```

---

## 4. Run it

```bash
.venv/bin/uvicorn docmind.api:app_factory --factory --reload
```
- **Chat UI (browser): http://127.0.0.1:8000/** — drag in a document, then ask questions
- Interactive Swagger docs: http://127.0.0.1:8000/docs
- Health check: `curl http://127.0.0.1:8000/health` → `{"status":"ok",...}`

> Use `127.0.0.1` rather than `localhost`: on some machines `localhost` resolves to IPv6 first
> and can hit a different listener (see [Troubleshooting](#9-troubleshooting)).

> **First start is slow**: the embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded
> and cached. Later starts are fast. Indexed data persists in `./data/chroma`.

Stop with `Ctrl+C`.

---

## 5. Try it (upload + ask)

**1. Upload a document** (a sample is included)
```bash
curl -F file=@eval/sample_handbook.md http://127.0.0.1:8000/documents
# {"filename":"sample_handbook.md","chunks_indexed":N}
```

**2. Ask a question**
```bash
curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What is the default chunk size?"}'
```
Response:
```json
{
  "answer": "The default chunk size is 800 characters [1].",
  "sources": [{"index": 1, "source": "sample_handbook.md", "page": 1, "snippet": "..."}],
  "latency_ms": 900
}
```

**3. Stream the answer (SSE)**
```bash
curl -N http://127.0.0.1:8000/ask/stream -H 'content-type: application/json' \
  -d '{"question":"How do clients authenticate with the API?"}'
```

**If you set `DOCMIND_API_KEY`**, add `-H 'X-API-Key: <your key>'` to every `/documents` and `/ask*` call.

Optional per-request override: `"top_k": 8` (1–20) in the `/ask` body.

---

## 6. Configuration

All settings are env vars with the prefix `DOCMIND_` (or put them in `.env`).

| Variable | Default | Meaning |
|---|---|---|
| `DOCMIND_LLM_PROVIDER` | `ollama` | `ollama` \| `huggingface` \| `anthropic` |
| `DOCMIND_LLM_MODEL` | `llama3.2` | Model name / repo id for the chosen provider |
| `DOCMIND_LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `DOCMIND_OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Where Ollama is running |
| `DOCMIND_HF_API_TOKEN` | – | Needed for `huggingface` |
| `DOCMIND_ANTHROPIC_API_KEY` | – | Needed for `anthropic` |
| `DOCMIND_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HF embedding model |
| `DOCMIND_CHROMA_DIR` | `./data/chroma` | Vector DB persistence folder |
| `DOCMIND_COLLECTION` | `docmind` | Chroma collection name |
| `DOCMIND_CHUNK_SIZE` / `DOCMIND_CHUNK_OVERLAP` | `800` / `120` | Chunking |
| `DOCMIND_TOP_K` | `4` | Chunks retrieved per question |
| `DOCMIND_API_KEY` | – | If set, clients must send `X-API-Key` |
| `DOCMIND_MAX_UPLOAD_MB` | `10` | Upload size limit |
| `DOCMIND_LOG_LEVEL` | `INFO` | Logging level |

> Changing `DOCMIND_EMBEDDING_MODEL` requires a fresh index: delete `./data/chroma` and re-upload.

---

## 7. Tests, lint, evaluation

```bash
.venv/bin/pytest -q                       # unit/API tests (fakes, no network)
.venv/bin/ruff check .                    # lint

# Retrieval quality (free, no LLM needed)
PYTHONPATH=src .venv/bin/python eval/run_eval.py --retrieval-only
# Retrieval + answer accuracy using your configured LLM
PYTHONPATH=src .venv/bin/python eval/run_eval.py
```
The eval indexes `eval/sample_handbook.md` in memory, runs every question in
`eval/dataset.jsonl`, and exits non-zero if hit-rate@k < 0.75 or answer accuracy < 0.6
(override with `--min-hit-rate` / `--min-answer-acc`). CI runs it on every push.

---

## 8. Run with Docker

```bash
cp .env.example .env            # required: compose reads this file
docker compose up --build
```
- API at http://127.0.0.1:8000; data and model cache live in named volumes.
- Compose points the app at **Ollama running on your host**
  (`http://host.docker.internal:11434`), so start Ollama on the host first.
- Using Anthropic/HF instead? Set the provider and key in `.env` — no Ollama needed.
  (Anthropic needs the extra installed; add `anthropic` to the Dockerfile's `pip install .[anthropic]`.)
- The image is large (several GB) because `sentence-transformers` pulls in PyTorch.

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` to port 11434 | Ollama isn't running: `ollama serve`, and check `ollama list` shows your model |
| `/ask` returns 500 / "Empty reply from server" while Ollama is running | `localhost` resolved to IPv6 (`::1`) and something dropped the connection. Set `DOCMIND_OLLAMA_BASE_URL=http://127.0.0.1:11434` |
| Sources show unrelated documents | Retrieval returns the top-k chunks even if only loosely related, and old uploads stay indexed. Stop the server, delete `./data/chroma`, and re-upload only what you need |
| `model 'llama3.2' not found` | `ollama pull llama3.2` (or match `DOCMIND_LLM_MODEL` to a pulled model) |
| `ModuleNotFoundError: langchain_anthropic` | `uv pip install -e ".[anthropic]"` |
| `401 Invalid or missing X-API-Key` | Send the header matching `DOCMIND_API_KEY`, or unset it |
| `415 Unsupported type` | Only `.pdf`, `.txt`, `.md` are accepted |
| `413 File exceeds N MB` | Raise `DOCMIND_MAX_UPLOAD_MB` |
| `422 No extractable text` | Likely a scanned/image-only PDF (no OCR support) |
| Answer is "I don't know based on the provided documents." | Nothing relevant was retrieved — upload the doc first, or raise `top_k` |
| Slow first request/startup | Embedding model is downloading; one-time |

---

## 10. Engineering decisions

| Concern | What was done | Why |
|---|---|---|
| Provider lock-in | `providers.py` factory: Ollama / HF / Anthropic via env var | swap models without code changes |
| Testability | LLM, embeddings, store are **injected**; tests use fakes | tests run in ~2s, no network or GPU |
| Idempotent ingestion | deterministic chunk IDs (sha256) | re-uploading a file never duplicates |
| Hallucination control | "answer only from context", cite `[n]`, explicit "I don't know"; empty retrieval short-circuits without calling the LLM | cheaper and safer |
| Prompt injection | context wrapped in `<context>` tags, labelled untrusted | basic defence for uploaded docs |
| API security | optional `X-API-Key` (constant-time compare), size limit, extension allow-list, filename sanitising | upload endpoints are an attack surface |
| Observability | request-ID middleware, structured latency logs | debuggable in production |
| Quality gate | `eval/run_eval.py` computes hit-rate@k + answer accuracy, non-zero exit on regression, runs in CI | RAG changes are measured, not guessed |
| Delivery | Dockerfile (non-root, healthcheck), compose, GitHub Actions (ruff, pytest, eval, docker build) | reproducible builds |

## 11. Roadmap
- Add a reranker (cross-encoder) and hybrid BM25 + vector search.
- Per-user collections and auth (JWT) for multi-tenancy.
- LLM-as-judge faithfulness scoring (RAGAS) in the eval harness.
- Metrics endpoint (Prometheus) and tracing (LangSmith / OpenTelemetry).
