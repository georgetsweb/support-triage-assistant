"""Tests for the API and pipeline. The ML model and Claude are replaced with fakes, so no API cost and no database."""

import sys
from pathlib import Path

import anthropic
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import api  # noqa: E402
import classifier  # noqa: E402
import pipeline  # noqa: E402


@pytest.fixture
def fake_world(monkeypatch, tmp_path):
    """Temporary database, fake ML model, fake Claude. Records which classifier was used."""
    calls = []
    monkeypatch.setattr(classifier, "DB_PATH", tmp_path / "test.db")

    def fake_predict(text):
        return ("REFUND", 0.95) if "refund" in text else ("ACCOUNT", 0.20)

    def fake_claude(text, model):
        calls.append(model)
        return "PAYMENT", 0.0001

    def fake_draft(text):
        return {"reply": "Hello\n\nSources: Payment problems", "sources": ["Payment problems"],
                "sources_valid": True, "cost": 0.01}

    monkeypatch.setattr(classifier, "predict", fake_predict)
    monkeypatch.setattr(pipeline.llm_classifier, "classify_claude", fake_claude)
    monkeypatch.setattr(pipeline.rag, "draft_reply", fake_draft)
    return calls


def test_confident_ml_prediction_skips_the_llm(fake_world):
    ticket = pipeline.process_ticket("I want a refund", draft=False)
    assert ticket["category"] == "REFUND"
    assert ticket["classified_by"] == "ML model"
    assert ticket["team"] == "Returns & Refunds"
    assert fake_world == []  # Claude was never called


def test_unsure_ml_prediction_goes_to_haiku(fake_world):
    ticket = pipeline.process_ticket("card charged twice!!")
    assert ticket["category"] == "PAYMENT"
    assert ticket["classified_by"] == "Claude Haiku 5.5"
    assert fake_world == ["claude-haiku-5-5"]
    assert ticket["sources"] == ["Payment problems"]
    assert ticket["needs_review"] is False


def test_without_api_key_falls_back_to_ml_and_flags_for_review(fake_world, monkeypatch):
    def no_key(*args, **kwargs):
        raise anthropic.AnthropicError("The api_key client option must be set")

    monkeypatch.setattr(pipeline.llm_classifier, "classify_claude", no_key)
    monkeypatch.setattr(pipeline.rag, "draft_reply", no_key)
    ticket = pipeline.process_ticket("card charged twice!!")
    assert ticket["category"] == "ACCOUNT"  # the ML model's guess
    assert ticket["reply"] is None
    assert ticket["needs_review"] is True


def test_every_category_has_a_team():
    assert set(pipeline.TEAMS) == set(pipeline.llm_classifier.CATEGORIES)


def test_api_creates_stores_and_returns_tickets(fake_world):
    client = TestClient(api.app)
    assert client.get("/tickets").json() == []

    created = client.post("/tickets", json={"message": "card charged twice!!"})
    assert created.status_code == 201
    body = created.json()
    assert body["team"] == "Billing & Payments"

    assert client.get(f"/tickets/{body['id']}").json()["message"] == "card charged twice!!"
    assert len(client.get("/tickets").json()) == 1
    assert client.get("/tickets/999").status_code == 404


def test_agent_endpoint_returns_the_steps(monkeypatch):
    def fake_agent(message):
        return {"id": 1, "created_at": "2026-11-30T10:00:00+00:00", "message": message, "category": "ORDER",
                "confidence": 0.9, "classified_by": "ML model", "team": "Orders & Delivery", "reply": "Hi",
                "sources": [], "needs_review": True, "escalated": False, "cost_usd": 0.05, "seconds": 9.0,
                "steps": [{"tool": "lookup_order", "input": {"order_number": "48213"}, "result": "{}"}]}

    monkeypatch.setattr(api.agent, "run_agent", fake_agent)
    body = TestClient(api.app).post("/agent/tickets", json={"message": "where is order 48213"}).json()
    assert body["steps"][0]["tool"] == "lookup_order"
    assert body["escalated"] is False


def test_api_rejects_empty_messages(fake_world):
    assert TestClient(api.app).post("/tickets", json={"message": ""}).status_code == 422
