from fastapi.testclient import TestClient

from docmind.api import create_app


def upload(client, name="geo.txt", content=b"Paris is the capital of France. " * 20):
    return client.post("/documents", files={"file": (name, content)})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert "x-request-id" in r.headers


def test_upload_then_ask(client):
    r = upload(client)
    assert r.status_code == 200 and r.json()["chunks_indexed"] >= 1
    r = client.post("/ask", json={"question": "What is the capital of France?"})
    body = r.json()
    assert r.status_code == 200
    assert "Paris" in body["answer"]
    assert body["sources"][0]["source"] == "geo.txt"


def test_rejects_unsupported_type(client):
    assert upload(client, "evil.exe", b"MZ").status_code == 415


def test_rejects_empty_file(client):
    assert upload(client, "empty.txt", b"   ").status_code == 422


def test_rejects_oversized_file(service, settings):
    settings.max_upload_mb = 1
    with TestClient(create_app(service=service, settings=settings)) as c:
        assert upload(c, "big.txt", b"a" * (1024 * 1024 + 10)).status_code == 413


def test_path_traversal_filename_is_sanitised(client):
    r = upload(client, "../../etc/passwd.txt")
    assert r.status_code == 200 and r.json()["filename"] == "passwd.txt"


def test_validation_error_on_short_question(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_api_key_enforced(service, settings):
    settings.api_key = "secret"
    with TestClient(create_app(service=service, settings=settings)) as c:
        assert c.post("/ask", json={"question": "hello there"}).status_code == 401
        ok = c.post("/ask", json={"question": "hello there"}, headers={"X-API-Key": "secret"})
        assert ok.status_code == 200


def test_stream(client):
    upload(client)
    with client.stream("POST", "/ask/stream", json={"question": "capital of France?"}) as r:
        text = "".join(r.iter_text())
    assert "event: sources" in text and "event: token" in text and "[DONE]" in text
    assert "geo.txt" in text


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "DocMind" in r.text
