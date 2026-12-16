from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.security import require_api_key

app = FastAPI()


@app.get("/protected", dependencies=[Depends(require_api_key)])
def protected():
    return {"ok": True}


client = TestClient(app)


def test_auth_disabled_when_no_key_configured(monkeypatch):
    monkeypatch.setattr(settings, "RAG_API_KEY", "")
    assert client.get("/protected").status_code == 200


def test_missing_key_rejected(monkeypatch):
    monkeypatch.setattr(settings, "RAG_API_KEY", "s3cret")
    assert client.get("/protected").status_code == 401


def test_wrong_key_rejected(monkeypatch):
    monkeypatch.setattr(settings, "RAG_API_KEY", "s3cret")
    assert client.get("/protected", headers={"X-API-Key": "nope"}).status_code == 401


def test_correct_key_accepted(monkeypatch):
    monkeypatch.setattr(settings, "RAG_API_KEY", "s3cret")
    assert client.get("/protected", headers={"X-API-Key": "s3cret"}).status_code == 200
