import pytest
from httpx import AsyncClient, ASGITransport

from src.api import app
from src.config import settings


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


VALID_PAYLOAD = {
    "raw_text": "explain Newton's third law",
    "student_id": "stu-1",
    "session_id": "ses-1",
}


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "llm_enabled" in data
        assert "model" in data


class TestTranspileEndpoint:
    @pytest.mark.asyncio
    async def test_valid_request_returns_200(self, client):
        resp = await client.post("/transpile", json=VALID_PAYLOAD)
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_response_shape(self, client):
        resp = await client.post("/transpile", json=VALID_PAYLOAD)
        data = resp.json()
        assert "transpile_id" in data
        assert "original" in data
        assert "cleaned" in data
        assert "structured" in data
        assert "intent" in data
        assert "emotion" in data
        assert "language_detected" in data
        assert "confidence" in data
        assert "latency_ms" in data
        assert "used_llm" in data

    @pytest.mark.asyncio
    async def test_empty_raw_text_returns_422(self, client):
        resp = await client.post("/transpile", json={**VALID_PAYLOAD, "raw_text": ""})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_missing_student_id_returns_422(self, client):
        payload = {"raw_text": "explain this", "session_id": "ses-1"}
        resp = await client.post("/transpile", json=payload)
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_original_matches_input(self, client):
        resp = await client.post("/transpile", json=VALID_PAYLOAD)
        assert resp.json()["original"] == VALID_PAYLOAD["raw_text"]

    @pytest.mark.asyncio
    async def test_latency_ms_positive(self, client):
        resp = await client.post("/transpile", json=VALID_PAYLOAD)
        assert resp.json()["latency_ms"] > 0


class TestApiKeyAuth:
    @pytest.mark.asyncio
    async def test_no_api_key_configured_allows_all(self, client, monkeypatch):
        monkeypatch.setattr(settings, "API_KEY", "")
        resp = await client.post("/transpile", json=VALID_PAYLOAD)
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_correct_api_key_passes(self, client, monkeypatch):
        monkeypatch.setattr(settings, "API_KEY", "secret123")
        resp = await client.post(
            "/transpile",
            json=VALID_PAYLOAD,
            headers={"X-API-Key": "secret123"},
        )
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_wrong_api_key_returns_403(self, client, monkeypatch):
        monkeypatch.setattr(settings, "API_KEY", "secret123")
        resp = await client.post(
            "/transpile",
            json=VALID_PAYLOAD,
            headers={"X-API-Key": "wrong"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_missing_api_key_returns_403(self, client, monkeypatch):
        monkeypatch.setattr(settings, "API_KEY", "secret123")
        resp = await client.post("/transpile", json=VALID_PAYLOAD)
        assert resp.status_code == 403


class TestMetrics:
    @pytest.mark.asyncio
    async def test_metrics_endpoint_returns_200(self, client):
        # Trigger a transpile first so counters exist
        await client.post("/transpile", json=VALID_PAYLOAD)
        resp = await client.get("/metrics")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_metrics_contains_transpile_total(self, client):
        await client.post("/transpile", json=VALID_PAYLOAD)
        resp = await client.get("/metrics")
        assert "transpile_total" in resp.text
