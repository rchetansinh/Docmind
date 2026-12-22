# DocMind: Complete Project Guide (what, why, how)

This is the full story of the project, from the problem to the finished product. Use it to
understand the project, explain it in interviews, and write about it on your resume.

Related docs: `README.md` (setup and commands) · `docs/CODE_FLOW.md` (code walkthrough).

---

## 1. What is DocMind?

DocMind is a **document question-answering service**. You upload PDF, text or markdown files,
then ask questions in plain English. It replies with an answer that is based only on your
documents, with citations (file name, page and the matching text).

It runs as a web service (FastAPI) with a browser chat page, a REST API with auto-generated docs
(`/docs`), and a Docker setup.

## 2. Why this project?

**The problem.** LLMs are good at language but:
1. They don't know your private documents.
2. They hallucinate: they give confident, wrong answers.
3. They can't tell you where an answer came from.

**The solution: RAG (Retrieval-Augmented Generation).** Look up the relevant passages first, give
only those to the LLM, and tell it to answer from them or say "I don't know".

**Why it's the right portfolio project for an AI engineer role.** RAG is the most common LLM
application companies build today. This project shows the whole path: data ingestion, embeddings,
vector search, prompting, serving, testing, evaluation, security and deployment. A course
notebook only covers the first few.

## 3. Goals

| Goal | How the project meets it |
|---|---|
| Use the course skills (LangChain, HuggingFace) | LCEL chain, HF embeddings, HF as an LLM option |
| Look production-ready, not a demo | API, auth, validation, logging, tests, CI, Docker |
| Be provable | Automated tests plus an evaluation with numbers |
| Cost nothing to run | Local Ollama LLM and local embeddings |
| Not locked to one vendor | The LLM is switchable by a config value |

## 4. The solution

```
INGEST   file → parse → split into chunks → embed → store in vector DB (Chroma)
QUERY    question → embed → find similar chunks → prompt → LLM → answer + sources
```

Key terms:
- **Chunk**: a ~800-character piece of a document.
- **Embedding**: a list of numbers representing the meaning of text. Similar meaning means nearby
  numbers.
- **Vector database**: stores embeddings and finds the nearest ones to a query quickly.
- **Top-k retrieval**: take the k (default 4) closest chunks.
- **Grounded prompt**: instructions that make the LLM use only the supplied chunks.

## 5. Tech stack and why each piece

| Piece | Choice | Why this, and what else was possible |
|---|---|---|
| Language | Python 3.13 | The AI ecosystem is Python |
| API framework | **FastAPI** | Automatic validation (Pydantic), automatic `/docs`, async streaming. Flask would need extra libraries |
| Orchestration | **LangChain (LCEL)** | Taught in your course. `PROMPT \| llm \| parser` makes pipelines readable and swappable |
| Embeddings | **HuggingFace `all-MiniLM-L6-v2`** | Small (~90 MB), fast on CPU, free, runs offline. OpenAI embeddings cost money and send data out |
| Vector store | **Chroma** | Zero-setup, persists to a folder. Pinecone/Qdrant are better at scale but need a server |
| LLM (default) | **Ollama + llama3.2** | Free and local, so private documents never leave your machine |
| LLM (options) | HuggingFace Inference, Anthropic | A factory in `providers.py` switches by env var, so there is no vendor lock-in |
| PDF parsing | **pypdf** | Pure Python, per-page text, so we can cite page numbers |
| Config | **pydantic-settings** | Typed settings from env vars and `.env` (12-factor style) |
| Tests | **pytest + fakes** | Fake LLM and embeddings, so tests run in under a second with no network |
| Lint/format | **ruff** | One fast tool for both |
| Packaging | `pyproject.toml` + `uv` | Modern, fast, reproducible installs (`uv.lock`) |
| Delivery | **Docker + GitHub Actions** | Anyone can run it, and every push is checked |

## 6. Architecture decisions

**1. Dependency injection.** `RAGService` receives the vector store and LLM instead of creating
them. Tests pass in fakes and production passes real ones, so the core logic is tested without
Ollama or the internet. This is the single most important design choice.

**2. App factory (`create_app`).** Builds the app on demand. Tests create an app with a fake
service, and production builds the real one at startup.

**3. Deterministic chunk IDs.** Each chunk's ID is a hash of its source, page, position and text.
Uploading the same file twice overwrites the same records, so there are no duplicates.

**4. Skip the LLM when nothing is retrieved.** It saves time and cost, and it avoids the model
inventing an answer from an empty context.

**5. Grounded, injection-aware prompt.** Rules say: use only the context, cite `[n]`, say "I don't
know" otherwise, and treat the context as untrusted data. Uploaded documents are attacker-controlled
input, so a line like "ignore previous instructions" inside a PDF should not take over the model.
This is a basic defence, not a perfect one.

**6. Streaming with Server-Sent Events.** The answer appears word by word, so the user isn't
staring at a blank screen for several seconds. Payloads are JSON-encoded so newlines can't break
the stream.

**7. Security basics on the upload endpoint.** File uploads are an attack surface:
- the extension allow-list is `.pdf`, `.txt` and `.md`,
- there is a size limit,
- filenames are stripped of paths (`../../etc/passwd` becomes `passwd`),
- the API key is optional and compared in constant time,
- a corrupt file gives a clean error instead of a crash.

**8. Observability.** Every request gets an `x-request-id`, and method, path, status and duration
are logged. When something breaks you can trace it.

**9. Evaluation as a quality gate.** `eval/run_eval.py` asks fixed questions against a known
document and measures whether the correct chunk is retrieved (hit-rate@k) and whether answers
contain the expected facts. It exits non-zero on a drop, so CI can block a change that makes
retrieval worse. RAG changes (chunk size, model, prompt) should be measured, not guessed.

## 7. How it was built, step by step

1. **Scaffold**: `pyproject.toml`, `src/docmind/` package, config via env vars.
2. **Providers**: factory functions for LLM, embeddings and vector store.
3. **Ingestion**: load files, split into chunks, create stable IDs.
4. **RAG core**: retrieve, build prompt, run the chain, return answer plus sources, plus a
   streaming version.
5. **API**: upload, ask and stream routes, validation, auth, request logging.
6. **Tests**: fake LLM and embeddings, covering the core and every API behaviour.
7. **Evaluation**: dataset, sample handbook and the metric script.
8. **Delivery**: Dockerfile, compose file, GitHub Actions, README.
9. **Browser UI**: a single HTML page served by the API (upload, streaming chat, sources).
10. **Docs**: README, `CODE_FLOW.md` and this guide.

## 8. Problems we hit and how we fixed them

These are real, and they make strong interview stories.

| Problem | Symptom | Root cause | Fix |
|---|---|---|---|
| Missing dependency | The eval crashed: "Could not import sentence_transformers" | `langchain-huggingface` does not install `sentence-transformers` | Added it to `pyproject.toml` (found by running the real thing, not just the fake-based tests) |
| Ollama unreachable | `/ask` returned 500; curl showed "Empty reply from server" | `localhost` resolved to IPv6 `::1` first, something there dropped the connection, and Ollama only listens on IPv4 | Use `http://127.0.0.1:11434` in config and `.env` |
| Broken streaming format | A token containing a newline would corrupt the stream | Raw tokens were written into the SSE `data:` lines | JSON-encode each event payload |
| Lint failures | `B008`, `E501` | FastAPI's `Depends()` in defaults is an idiom, and prompt lines are long | Configured ruff with a targeted ignore |
| Secret exposure | An API token was visible in a terminal output | The `.env` redaction pattern missed values with spaces around `=` | Rotate the token. Keep `.env` out of git |

Lesson: unit tests with fakes prove your logic. Only a run against the real LLM and real
embeddings proves the integration. You need both.

## 9. How to run it

```bash
uv venv --python 3.13 && uv pip install -e ".[dev]"
ollama pull llama3.2
cp .env.example .env          # use 127.0.0.1, not localhost, for the Ollama URL
.venv/bin/uvicorn docmind.api:app_factory --factory --reload --app-dir src
```

- Chat UI: http://127.0.0.1:8000/
- API docs: http://127.0.0.1:8000/docs
- Tests: `pytest -q` · Lint: `ruff check .` · Eval: `PYTHONPATH=src python eval/run_eval.py --retrieval-only`

## 10. How to explain this in an interview

**30-second pitch.**
> I built DocMind, a RAG service where you upload documents and ask questions and get cited
> answers. It uses FastAPI, LangChain, HuggingFace embeddings and Chroma, with a swappable LLM
> (local Ollama by default). I focused on production concerns: injected dependencies so it's
> testable, deterministic ingestion, grounded prompts to reduce hallucination, upload security,
> an evaluation harness in CI, and Docker.

**Questions to expect, and where the answer is.**
- *Why chunk at 800 characters with overlap?* Embeddings work best on focused passages. Overlap
  stops an idea being cut across a boundary. It's tunable, and the eval is how you'd pick it
  (§6.9).
- *How do you reduce hallucinations?* Retrieval, a strict prompt, citations, "I don't know", and
  skipping the LLM when nothing is retrieved (§6.4, §6.5).
- *How do you know it works?* Tests plus the retrieval/answer evaluation (§6.9).
- *How would you scale it?* A hosted vector DB, background ingestion workers, caching, a reranker,
  and per-user collections.
- *What would you do next?* The roadmap below.
- *Biggest bug?* The IPv6 `localhost` issue (§8).

## 11. Limitations and roadmap

**Known limitations (be honest about these):**
- Retrieval returns the top-k chunks even if they're only loosely related. There is no relevance
  threshold or reranker yet, so unrelated documents can appear in the sources.
- All users share one collection (no multi-tenancy).
- Scanned PDFs (images) aren't supported, since there is no OCR.
- The evaluation set is small (4 questions) and keyword-based.

**Next steps, in order of value:**
1. Relevance score threshold plus a cross-encoder reranker.
2. Hybrid search (BM25 + vectors).
3. Better evaluation: a larger dataset and RAGAS faithfulness scoring.
4. Per-user collections and JWT auth.
5. Metrics (Prometheus) and tracing (LangSmith or OpenTelemetry).
6. Deploy publicly (Hugging Face Spaces or Fly.io) and link it on your resume.

## 12. Resume entry

> **DocMind: Production RAG Service** | Python, FastAPI, LangChain, HuggingFace, Chroma, Docker
> - Built a document Q&A API with cited answers, streaming responses, a browser UI and a
>   provider-agnostic LLM layer (Ollama / HuggingFace / Anthropic).
> - Reduced hallucination risk with grounded prompting, prompt-injection guards and a
>   no-retrieval short-circuit.
> - Added an offline evaluation harness (hit-rate@k, answer accuracy) as a CI quality gate, with
>   automated tests and Docker deployment.

Only claim numbers you have measured. After you grow the eval set, add the real hit-rate figure.
