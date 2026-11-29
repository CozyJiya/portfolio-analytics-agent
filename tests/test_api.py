import pytest

pytest.importorskip("fastapi")
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import api

    monkeypatch.setattr(api, "settings", api.get_settings())
    api._local.__dict__.clear()
    return TestClient(api.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"


def test_exposure_endpoint(client):
    body = client.get("/portfolios/international equity/sector-exposure").json()
    assert body["portfolio_name"] == "International Equity Fund"
    assert client.get("/portfolios/nope nope/sector-exposure").status_code == 404


def test_ask_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_concurrent_requests(client):
    def call(_):
        return client.get("/portfolios/Tech Innovation Fund/sector-exposure").json()["exposures"][0]["sector"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(call, range(32))) == {"Technology"}
