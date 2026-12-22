"""FastAPI service: health, upload, ask, streaming ask."""

import json
import logging
import secrets
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, get_settings
from .ingest import SUPPORTED, UnsupportedFileType, load_file
from .rag import RAGService

log = logging.getLogger("docmind.api")
STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceOut(BaseModel):
    index: int
    source: str
    page: int | None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    latency_ms: int


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int


def _build_default_service(settings: Settings) -> RAGService:
    from .providers import build_embeddings, build_llm, build_vectorstore

    store = build_vectorstore(settings, build_embeddings(settings))
    return RAGService(store, build_llm(settings), settings)


def create_app(service: RAGService | None = None, settings: Settings | None = None) -> FastAPI:
    """App factory. Tests inject a fake `service`; production builds the real one lazily."""
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or _build_default_service(settings)
        yield

    app = FastAPI(title="DocMind", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        log.info(
            "rid=%s %s %s -> %d (%dms)",
            rid,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - start) * 1000,
        )
        return response

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key and not (
            x_api_key and secrets.compare_digest(x_api_key, settings.api_key)
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    def get_service(request: Request) -> RAGService:
        return request.app.state.service

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.post("/documents", response_model=UploadResponse, dependencies=[Depends(require_key)])
    async def upload(file: UploadFile = File(...), svc: RAGService = Depends(get_service)):
        name = Path(file.filename or "upload").name  # strip any path components
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED:
            raise HTTPException(415, f"Unsupported type '{suffix}'. Use {sorted(SUPPORTED)}")

        data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{suffix}"
            path.write_bytes(data)
            try:
                docs = load_file(path, display_name=name)
            except UnsupportedFileType as e:
                raise HTTPException(415, str(e)) from e
            except Exception as e:  # corrupt PDF etc.
                log.warning("failed to parse %s: %s", name, e)
                raise HTTPException(422, "Could not parse file") from e

        if not docs:
            raise HTTPException(422, "No extractable text in file")
        return UploadResponse(filename=name, chunks_indexed=svc.ingest(docs))

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_key)])
    def ask(body: AskRequest, svc: RAGService = Depends(get_service)):
        ans = svc.ask(body.question, body.top_k)
        return AskResponse(
            answer=ans.answer,
            sources=[SourceOut(**s.__dict__) for s in ans.sources],
            latency_ms=ans.latency_ms,
        )

    @app.post("/ask/stream", dependencies=[Depends(require_key)])
    async def ask_stream(body: AskRequest, svc: RAGService = Depends(get_service)):
        async def events():
            # JSON-encode payloads so newlines inside tokens can't break SSE framing
            try:
                async for kind, payload in svc.astream(body.question, body.top_k):
                    if kind == "sources":
                        payload = [s.__dict__ for s in payload]
                    yield f"event: {kind}\ndata: {json.dumps(payload)}\n\n"
            except Exception:
                log.exception("stream failed")
                msg = json.dumps("Generation failed. Is the LLM running?")
                yield f"event: error\ndata: {msg}\n\n"
            yield "event: done\ndata: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


def app_factory() -> FastAPI:  # uvicorn --factory docmind.api:app_factory
    return create_app()
