import pytest

from services.agent_service import approval
from services.agent_service.approval import ApprovalStore, TicketProposal


@pytest.fixture
def proposal():
    return TicketProposal("Issue", "Details", "normal")


def test_approve_once(proposal):
    store = ApprovalStore()
    token = store.propose("session-a", proposal)
    assert store.decide("session-a", token, True) == proposal
    with pytest.raises(KeyError):
        store.decide("session-a", token, True)


def test_reject_consumes_token(proposal):
    store = ApprovalStore()
    token = store.propose("session-a", proposal)
    assert store.decide("session-a", token, False) is None
    with pytest.raises(KeyError):
        store.decide("session-a", token, True)


def test_other_session_cannot_decide(proposal):
    store = ApprovalStore()
    token = store.propose("session-a", proposal)
    with pytest.raises(KeyError):
        store.decide("session-b", token, True)
    assert store.decide("session-a", token, True) == proposal


def test_expired_approval(monkeypatch, proposal):
    monkeypatch.setattr(approval, "time", lambda: 100)
    store = ApprovalStore(ttl_seconds=5)
    token = store.propose("session-a", proposal)
    monkeypatch.setattr(approval, "time", lambda: 105)
    with pytest.raises(KeyError):
        store.decide("session-a", token, True)


def test_unknown_token():
    with pytest.raises(KeyError):
        ApprovalStore().decide("session-a", "unknown", True)


@pytest.mark.parametrize("value", [1, 0, "yes", "true", "false", None])
def test_decision_requires_json_boolean(value):
    from pydantic import ValidationError

    from services.agent_service.main import ApprovalRequest

    with pytest.raises(ValidationError):
        ApprovalRequest(session_id="session-a", token="token", approved=value)


def test_restart_and_second_worker(tmp_path, proposal):
    path = str(tmp_path / "pending.db")
    first = ApprovalStore(database=path)
    token = first.propose("owner", proposal)
    first.close()
    second = ApprovalStore(database=path)
    third = ApprovalStore(database=path)
    try:
        assert second.decide("owner", token, True) == proposal
        with pytest.raises(KeyError):
            third.decide("owner", token, True)
    finally:
        second.close()
        third.close()
