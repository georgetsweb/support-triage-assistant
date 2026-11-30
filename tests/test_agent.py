"""Tests for the agent. Claude is replaced by a fake that plays back scripted responses: no API cost."""

import sys
from pathlib import Path
from types import SimpleNamespace

import anthropic
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import agent  # noqa: E402
import llm  # noqa: E402


def tool_call(name, tool_input, call_id):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=call_id)


def response(*blocks):
    return SimpleNamespace(stop_reason="tool_use", content=list(blocks),
                           usage=SimpleNamespace(input_tokens=1000, output_tokens=100))


class FakeClaude:
    """Returns the scripted responses one by one and records every request."""

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})  # a copy, as sent at the time
        return next(self.responses)


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(agent.pipeline, "classify", lambda message: ("ORDER", 0.9, "ML model", 0.0))
    monkeypatch.setattr(agent, "search_help_articles", lambda query: ("article text", {"Tracking your order"}))

    def use(fake):
        monkeypatch.setattr(llm, "client", lambda: fake)
        return fake
    return use


def test_lookup_order_finds_real_orders_and_reports_missing_ones():
    assert '"status": "Shipped"' in agent.lookup_order("48213")
    assert '"status": "Processing"' in agent.lookup_order("#50122")
    assert agent.lookup_order("99999").startswith("No order found")


def test_agent_runs_tools_then_submits_a_cited_reply(setup):
    fake = setup(FakeClaude(
        response(tool_call("lookup_order", {"order_number": "48213"}, "t1"),
                 tool_call("search_help_articles", {"query": "tracking"}, "t2")),
        response(tool_call("submit_reply", {"reply": "Your order shipped.", "sources": ["Tracking your order"]}, "t3")),
    ))
    ticket = agent.run_agent("where is order 48213", save=False)

    assert [s["tool"] for s in ticket["steps"]] == ["lookup_order", "search_help_articles", "submit_reply"]
    assert ticket["reply"] == "Your order shipped."
    assert ticket["team"] == "Orders & Delivery"
    assert ticket["needs_review"] is False
    # The second request carried both tool results back, in one message, matched by id
    results = fake.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert '"Shipped"' in results[0]["content"]
    assert fake.requests[0]["model"] == llm.HAIKU  # the default
    assert "fallbacks" not in fake.requests[0]  # Haiku has no server-side fallback, so none is sent


def test_escalation_flags_the_ticket_for_review(setup):
    setup(FakeClaude(response(
        tool_call("escalate_to_human", {"reason": "legal threat"}, "t1"),
        tool_call("submit_reply", {"reply": "We're on it.", "sources": []}, "t2"))))
    ticket = agent.run_agent("I'm calling my lawyer", save=False)
    assert ticket["escalated"] is True
    assert ticket["needs_review"] is True


def test_citing_an_article_it_never_read_needs_review(setup):
    setup(FakeClaude(response(
        tool_call("submit_reply", {"reply": "Hi", "sources": ["Invented article"]}, "t1"))))
    assert agent.run_agent("hi", save=False)["needs_review"] is True


def test_without_api_key_the_ticket_goes_to_a_human(setup, monkeypatch):
    def no_key():
        raise anthropic.AnthropicError("The api_key client option must be set")
    monkeypatch.setattr(llm, "client", no_key)
    ticket = agent.run_agent("where is order 48213", save=False)
    assert ticket["reply"] is None
    assert ticket["needs_review"] is True
    assert ticket["team"] == "Orders & Delivery"  # routing still works without the LLM


def test_every_tool_schema_is_strict():
    for tool in agent.TOOLS:
        schema = tool["input_schema"]
        assert tool["strict"] is True
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
