from langchain_core.documents import Document

from docmind.ingest import chunk_ids, split_documents


def test_split_respects_chunk_size():
    docs = [Document(page_content="word " * 500, metadata={"source": "a.txt", "page": 1})]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert all(c.metadata["source"] == "a.txt" for c in chunks)


def test_chunk_ids_are_deterministic_and_unique():
    docs = [
        Document(page_content=f"chunk {i}", metadata={"source": "a", "page": 1}) for i in range(5)
    ]
    assert chunk_ids(docs) == chunk_ids(docs)
    assert len(set(chunk_ids(docs))) == 5


def test_ingest_is_idempotent(service):
    docs = [
        Document(
            page_content="Paris is the capital of France.", metadata={"source": "g.txt", "page": 1}
        )
    ]
    service.ingest(docs)
    service.ingest(docs)  # same upload twice
    assert len(service.retrieve("capital", k=10)) == 1


def test_ask_returns_sources(service):
    service.ingest(
        [
            Document(
                page_content="Paris is the capital of France.",
                metadata={"source": "g.txt", "page": 3},
            )
        ]
    )
    ans = service.ask("What is the capital of France?")
    assert "Paris" in ans.answer
    assert ans.sources[0].source == "g.txt" and ans.sources[0].page == 3


def test_ask_with_empty_store_does_not_call_llm(service):
    ans = service.ask("anything at all?")
    assert "don't know" in ans.answer.lower()
    assert ans.sources == []
