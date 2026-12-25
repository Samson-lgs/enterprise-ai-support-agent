"""Structural regression tests for the expanded support agent tree."""
import pytest

pytest.importorskip("google.adk")

from agents.support_agent.agent import build_support_agent  # noqa: E402


def test_specialist_tree():
    root = build_support_agent()
    agents = {agent.name: agent for agent in root.sub_agents}
    assert set(agents) == {
        "knowledge_agent", "escalation_agent",
        "diagnostic_agent", "resolution_agent",
    }
    assert "diagnostic_agent" in root.instruction
    assert "resolution_agent" in root.instruction
    for name in ("diagnostic_agent", "resolution_agent"):
        agent = agents[name]
        assert len(agent.tools) == 1
        assert agent.before_tool_callback is not None
        assert agent.before_model_callback is not None


def test_specialists_receive_only_read_only_search():
    def search(query: str) -> dict:
        return {"results": []}

    def ticket(title: str) -> dict:
        return {"ticket_id": "test"}

    root = build_support_agent(search_tool=search, ticket_tool=ticket)
    agents = {agent.name: agent for agent in root.sub_agents}
    for name in ("diagnostic_agent", "resolution_agent", "knowledge_agent"):
        assert agents[name].tools == [search]
    assert agents["escalation_agent"].tools == [ticket]
