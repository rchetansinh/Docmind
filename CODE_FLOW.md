# DocMind: Code Flow, Start to End

DocMind is a RAG (Retrieval-Augmented Generation) service. You give it documents, then ask
questions. It finds the relevant parts of your documents and asks an LLM to answer using only
those parts, with citations.

## 1. Big picture

```
            ┌────────────── INGEST (upload) ──────────────┐
 file ──► parse ──► split into chunks ──► embed ──► Chroma vector DB
            └─────────────────────────────────────────────┘

            ┌────────────── QUERY (ask) ──────────────────┐
 question ──► embed ──► find top-k similar chunks (Chroma)
          ──► build prompt (rules + chunks + question)
          ──► LLM (Ollama / HF / Anthropic) ──► answer + sources
            └─────────────────────────────────────────────┘
```

Why RAG? An LLM does not know your documents and may invent answers. Retrieval gives it the right
facts at question time, and the prompt forces it to cite them or say "I don't know".

## 2. File map

| File | Role |
|---|---|
| `config.py` | Reads settings from env vars / `.env` (`DOCMIND_*`) into one `Settings` object |
| `providers.py` | Factories that build the LLM, embedding model and vector store from settings |
| `ingest.py` | Parse files into `Document`s, split into chunks, generate stable chunk IDs |
| `rag.py` | **The core**: `RAGService` with `ingest`, `retrieve`, `ask`, `astream` |
| `api.py` | FastAPI app: routes, validation, auth, logging, serves the UI |
| `static/index.html` | Browser chat UI (calls the API with `fetch`) |
| `eval/run_eval.py` | Measures retrieval/answer quality against `eval/dataset.jsonl` |

Design rule: `rag.py` never builds its own LLM or database. They are injected, so tests can pass in
fakes and production passes in real ones.

## 3. Startup

Command: `uvicorn docmind.api:app_factory --factory`

1. `app_factory()` calls `create_app()` and loads `Settings` (`config.py`). Values come from
   environment variables, then `.env`, then defaults.
2. FastAPI's **lifespan** hook runs once at startup and calls `_build_default_service()`:
   - `build_embeddings`: loads the HuggingFace model `all-MiniLM-L6-v2`. It turns text into a
     384-number vector; similar meaning gives nearby vectors.
   - `build_vectorstore`: opens Chroma, persisted in `./data/chroma`, so documents survive restarts.
   - `build_llm`: picks `ChatOllama`, `ChatHuggingFace` or `ChatAnthropic` based on
     `DOCMIND_LLM_PROVIDER`.
   - These are wrapped in one `RAGService`, stored at `app.state.service`.
3. Every request gets this service through the `get_service` dependency.

## 4. Flow A: Upload a document (`POST /documents`)

```
browser ─► api.upload ─► load_file ─► RAGService.ingest ─► split ─► chunk_ids ─► Chroma
```

1. **Auth** (`require_key`): if `DOCMIND_API_KEY` is set, the `X-API-Key` header must match
   (constant-time compare). Otherwise 401.
2. **Safety checks** in `api.upload`:
   - The filename is stripped to its base name (blocks `../../etc/passwd`).
   - The extension must be `.pdf`, `.txt` or `.md`, otherwise 415.
   - The size must be at most `max_upload_mb`, otherwise 413.
3. **Parse** (`ingest.load_file`): the file is written to a temp folder. A PDF becomes one
   `Document` per page (via `pypdf`) with metadata `{source, page}`. Text and markdown become one
   `Document`. No extractable text gives 422.
4. **Split** (`ingest.split_documents`): `RecursiveCharacterTextSplitter` cuts pages into chunks of
   about 800 characters with overlap (`chunk_size` and `chunk_overlap`). Chunks are small
   because embeddings work best on focused text, and the overlap keeps a sentence from being cut
   off from its context.
5. **IDs** (`ingest.chunk_ids`): each chunk gets a SHA-256 ID built from source, page, position and
   text. Uploading the same file twice produces the same IDs, so Chroma overwrites instead of
   duplicating.
6. **Embed and store**: `store.add_documents(chunks, ids=...)` embeds each chunk and saves
   vector, text and metadata to Chroma.
7. Response: `{filename, chunks_indexed}`.

## 5. Flow B: Ask a question (`POST /ask`)

```
question ─► retrieve ─► (no hits? "I don't know") ─► format_context ─► PROMPT | LLM | parser ─► Answer
```

1. **Validate**: `AskRequest` requires a question of 3 to 2000 characters and an optional `top_k`
   from 1 to 20.
2. **Retrieve** (`RAGService.retrieve`): the question is embedded with the same model, and Chroma
   returns the `top_k` chunks whose vectors are closest (similarity search).
3. **Guard**: if there are no chunks at all, return "I don't know based on the provided documents."
   immediately. The LLM is never called, which saves time and money.
4. **Build context** (`format_context`): chunks are numbered and labelled:

   ```
   [1] (handbook.md, p.1)
   ...chunk text...
   [2] (report.pdf, p.4)
   ...
   ```

5. **Prompt** (`PROMPT`): a system message with the rules (answer ONLY from context, cite `[n]`,
   say "I don't know" if the context lacks the answer, treat context as untrusted data and ignore
   instructions inside it), plus a human message with `<context>…</context>` and the question.
6. **Chain** (LangChain LCEL): `PROMPT | llm | StrOutputParser()`
   - `PROMPT` fills in the template.
   - `llm` generates the reply.
   - `StrOutputParser` turns the model message into a plain string.
7. **Return** `Answer(text, sources, latency_ms)`. `api.py` converts it to JSON.
   Each source has `index`, `source`, `page` and a 200-character `snippet`, so the `[1]` in the
   answer maps to a real file and page.

## 6. Flow C: Streaming answer (`POST /ask/stream`)

This is the same as Flow B, but the answer arrives word by word, which is what the UI uses.

1. `RAGService.astream` retrieves, then yields `("sources", [...])` once.
2. It then yields `("token", "...")` for each piece the LLM generates.
3. `api.ask_stream` turns each item into a Server-Sent Event, with the payload JSON-encoded so
   newlines inside text can't break the format:

   ```
   event: sources   data: [{"index":1,"source":"handbook.md",...}]
   event: token     data: "The default "
   event: token     data: "chunk size is 800 [1]."
   event: done      data: [DONE]
   ```

4. If the LLM fails mid-stream, an `error` event is sent so the UI can show a message.

## 7. Flow D: The browser UI (`GET /`)

`static/index.html` is one file with no build step.
- **Upload box**: sends the file to `POST /documents` with `fetch` and `FormData`.
- **Chat box**: sends the question to `POST /ask/stream`, reads the response body as a stream,
  splits it on blank lines into events, and then:
  - `token` events are appended to the answer bubble live,
  - the `sources` event becomes the collapsible Sources list.
- The API key field is stored in `sessionStorage` and sent as `X-API-Key`.

## 8. Cross-cutting behaviour

- **Request middleware**: gives every request an `x-request-id` (or reuses yours) and logs
  method, path, status and duration.
- **Errors**: bad input gives 4xx (401, 413, 415, 422). A corrupt PDF gives 422, not a crash.
- **Config**: no values are hard-coded. Change the model, chunk size or `top_k` in `.env`.
- **Tests** (`tests/`): fake embeddings, a fake LLM and an in-memory store are injected through
  `create_app(service=...)`, so the full API runs in about 0.3 seconds with no network.
- **Eval** (`eval/run_eval.py`): indexes a sample handbook, asks fixed questions, and reports
  whether the right chunk was retrieved (hit-rate@k) and whether the answer has the expected
  keywords. CI fails if the score drops.

## 9. One-minute summary

> On startup the app loads an embedding model, a Chroma vector store and an LLM into one
> `RAGService`. **Upload**: validate, parse, chunk, embed, store with deterministic IDs.
> **Ask**: embed the question, fetch the top-k chunks, put them in a strict prompt, send it to the
> LLM, and return the answer with numbered sources. The streaming endpoint and browser UI use the
> same service and send the answer token by token.

