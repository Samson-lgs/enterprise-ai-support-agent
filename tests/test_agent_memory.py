from pathlib import Path
from unittest.mock import Mock

import pytest


def test_session_memory(monkeypatch):
    import requests
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    response = Mock()
    response.json.return_value = {"answer": "OK", "session_id": "s", "turn_id": "t", "citations": [], "ticket_ids": []}
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    path = str(Path(__file__).resolve().parents[1] / "ui/app.py")
    app = AppTest.from_file(path).run()

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception
    app.selectbox(key="language").select("Tamil")
    app.selectbox(key="platform").select("Windows")
    app.selectbox(key="detail").select("Detailed")
    click("Save preferences")

    other = AppTest.from_file(path).run()
    post.reset_mock()
    other.chat_input[0].set_value("Separate session").run()
    assert not other.exception
    assert "preferences" not in post.call_args.kwargs["json"]

    post.reset_mock()
    click("New conversation")
    app.chat_input[0].set_value("Help").run()
    assert post.call_args.kwargs["json"]["preferences"] == {"language": "Tamil", "platform": "Windows", "detail": "Detailed"}
    click("Forget preferences")
    for key in ("language", "platform", "detail"):
        assert app.selectbox(key=key).value == "Auto"
    click("New conversation")
    post.reset_mock()
    app.chat_input[0].set_value("Again").run()
    assert "preferences" not in post.call_args.kwargs["json"]
