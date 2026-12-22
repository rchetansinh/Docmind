import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore

from docmind.api import create_app
from docmind.config import Settings
from docmind.rag import RAGService


@pytest.fixture
def settings():
    return Settings(chunk_size=200, chunk_overlap=20, top_k=2)


@pytest.fixture
def service(settings):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=64))
    llm = FakeListChatModel(responses=["Paris is the capital of France [1]."] * 20)
    return RAGService(store, llm, settings)


@pytest.fixture
def client(service, settings):
    with TestClient(create_app(service=service, settings=settings)) as c:
        yield c
