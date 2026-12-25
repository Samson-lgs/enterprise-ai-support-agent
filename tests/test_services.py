"""Smoke tests for the Week 3 HTTP service endpoints."""

from __future__ import annotations

import asyncio
import json
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

TestClient = pytest.importorskip("fastapi.testclient").TestClient
rag_service = import_module("services.rag_service.main")


def assert_process_time_header(response) -> None:
    process_time = response.headers.get("X-Process-Time")
    assert process_time is not None
    assert float(process_time) >= 0


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def rag_client(monkeypatch: pytest.MonkeyPatch):
    embedding_factory = Mock(return_value=object())
    vectorstore = Mock()
    vectorstore_factory = Mock(return_value=vectorstore)
    test_app = rag_service.create_app(
        embedding_factory=embedding_factory,
        vectorstore_factory=vectorstore_factory,
    )
    with TestClient(test_app) as client:
        yield client, vectorstore, embedding_factory, vectorstore_factory


def test_rag_health_reports_store_ready_and_loads_once(rag_client) -> None:
    client, _vectorstore, embedding_factory, vectorstore_factory = rag_client

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "rag_service",
        "status": "ok",
        "vector_store_ready": True,
    }
    assert_process_time_header(response)
    embedding_factory.assert_called_once_with()
    vectorstore_factory.assert_called_once()


def test_ingest_chunks_and_persists_with_source_metadata(rag_client) -> None:
    client, vectorstore, _embedding_factory, _vectorstore_factory = rag_client

    response = client.post(
        "/ingest",
        json={
            "documents": [
                {
                    "source_filename": "identity.md",
                    "content": "## Identity\nUse the company identity portal.",
                }
            ],
            "chunk_size": 100,
            "chunk_overlap": 10,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "documents_ingested": 1,
        "chunks_indexed": 1,
    }
    call = vectorstore.add_documents.call_args.kwargs
    assert call["ids"] == ["identity.md::c0"]
    assert call["documents"][0].metadata["source_filename"] == "identity.md"
    assert call["documents"][0].metadata["section"] == "Identity"


def test_retrieve_returns_passages_and_applies_metadata_filters(
    rag_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, vectorstore, embedding_factory, _vectorstore_factory = rag_client
    from langchain_core.documents import Document

    document = Document(
        page_content="Use the company identity portal.",
        metadata={
            "source_filename": "identity.md",
            "section": "Identity",
            "chunk_id": "identity.md::c0",
        },
    )
    observed: dict[str, object] = {}

    def fake_query(
        actual_store: object,
        query: str,
        *,
        k: int,
        source_filename: str | None,
        section: str | None,
        doc_type: str | None,
    ):
        observed.update(
            store=actual_store,
            query=query,
            k=k,
            source_filename=source_filename,
            section=section,
            doc_type=doc_type,
        )
        return [(document, 0.125)]

    monkeypatch.setattr(rag_service, "query_vectorstore", fake_query)

    response = client.post(
        "/retrieve",
        json={
            "query": "identity portal",
            "k": 2,
            "source_filename": "identity.md",
            "section": "Identity",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "results": [
            {
                "content": "Use the company identity portal.",
                "source_filename": "identity.md",
                "section": "Identity",
                "chunk_id": "identity.md::c0",
                "score": 0.125,
            }
        ]
    }
    assert observed == {
        "store": vectorstore,
        "query": "identity portal",
        "k": 2,
        "source_filename": "identity.md",
        "section": "Identity",
        "doc_type": None,
    }
    embedding_factory.assert_called_once_with()


@pytest.mark.parametrize(
    "payload",
    [
        {
            "documents": [{"source_filename": "policy.md", "content": "Some policy."}],
            "unexpected": True,
        },
        {
            "documents": [{"source_filename": "policy.md", "content": "Some policy."}],
            "chunk_size": 10,
            "chunk_overlap": 10,
        },
        {
            "documents": [{"source_filename": "../policy.md", "content": "Some policy."}],
        },
    ],
)
def test_ingest_rejects_invalid_or_extra_fields(rag_client, payload: dict) -> None:
    client, _vectorstore, _embedding_factory, _vectorstore_factory = rag_client

    response = client.post("/ingest", json=payload)

    assert response.status_code == 422


def test_retrieve_requires_strict_positive_integer_limit(rag_client) -> None:
    client, _vectorstore, _embedding_factory, _vectorstore_factory = rag_client

    response = client.post("/retrieve", json={"query": "identity", "k": "2"})

    assert response.status_code == 422
    assert_process_time_header(response)


@pytest.fixture
def agent_client(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("google.adk")
    from google.genai import types

    import services.agent_service.main as agent_service

    class FakeRunner:
        def __init__(self) -> None:
            self.messages: list[tuple[str, str]] = []

        async def run_async(
            self,
            *,
            user_id: str,
            session_id: str,
            new_message: types.Content,
        ):
            self.messages.append((session_id, new_message.parts[0].text))
            yield SimpleNamespace(
                is_final_response=lambda: True,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=f"Processed: {new_message.parts[0].text}")],
                ),
            )

    monkeypatch.setenv("SLACK_INCOMING_WEBHOOK_URL", "")
    monkeypatch.setenv("ADK_SESSION_DB_URL", "sqlite+aiosqlite:///:memory:")
    runner = FakeRunner()
    test_app = agent_service.create_app(
        agent_factory=lambda _client, _rag_url, _webhook_url: object(),
        runner_factory=lambda _agent, _session_service: runner,
    )
    with TestClient(test_app) as client:
        yield client, runner


def test_agent_health_and_chat_keep_session_state(agent_client) -> None:
    client, runner = agent_client

    health = client.get("/health")
    first_reply = client.post("/chat", json={"message": "Hello"})
    session_id = first_reply.json()["session_id"]
    followup = client.post(
        "/chat",
        json={"message": "Continue", "session_id": session_id},
    )

    assert health.status_code == 200
    assert health.json() == {
        "service": "agent_service",
        "status": "ok",
        "ready": True,
        "slack_webhook_configured": False,
    }
    assert first_reply.status_code == 200
    first_data = first_reply.json()
    assert first_data["session_id"] == session_id
    assert first_data["answer"] == "Processed: Hello"
    assert len(first_data["turn_id"]) == 32
    assert first_data["citations"] == []
    assert first_data["ticket_ids"] == []
    assert_process_time_header(health)
    assert_process_time_header(first_reply)
    assert followup.json()["answer"] == "Processed: Continue"
    assert runner.messages == [(session_id, "Hello"), (session_id, "Continue")]


@pytest.mark.parametrize("diagnostic", [False, True])
def test_agent_chat_returns_retrieval_citations_and_ticket_ids(agent_client, diagnostic) -> None:
    row = {"source_filename": "identity.md", "section": "SSO", "chunk_id": "identity.md::c0"}
    batch = {"results": [row]}
    output = {"evidence": [batch, {}, batch]} if diagnostic else batch
    client, runner = agent_client
    from google.genai import types

    async def run_with_tool_results(**_kwargs):
        yield SimpleNamespace(
            content=types.Content(
                role="tool",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name="investigate_issue" if diagnostic else "search_knowledge_base",
                            response={"output": output},
                        )
                    ),
                    types.Part(
                        function_response=types.FunctionResponse(
                            name="create_support_ticket",
                            response={"ticket_id": "SUP-123"},
                        )
                    ),
                ],
            ),
            is_final_response=lambda: False,
        )
        yield SimpleNamespace(
            content=types.Content(
                role="model",
                parts=[types.Part(text="Escalation logged.")],
            ),
            is_final_response=lambda: True,
        )

    runner.run_async = run_with_tool_results
    response = client.post("/chat", json={"message": "Escalate this issue"})

    assert response.status_code == 200
    assert response.json()["citations"] == [
        {
            "source_filename": "identity.md",
            "section": "SSO",
            "chunk_id": "identity.md::c0",
        }
    ]
    assert response.json()["ticket_ids"] == ["SUP-123"]


def test_agent_chat_rejects_unknown_session(agent_client) -> None:
    client, _runner = agent_client

    response = client.post(
        "/chat",
        json={"message": "Continue", "session_id": "missing-session"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Session not found"
    assert_process_time_header(response)


def test_agent_feedback_is_logged_for_existing_session(
    agent_client,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _runner = agent_client
    feedback_path = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("SUPPORT_FEEDBACK_LOG", str(feedback_path))

    chat_response = client.post("/chat", json={"message": "Hello"})
    chat_data = chat_response.json()
    response = client.post(
        "/feedback",
        json={
            "session_id": chat_data["session_id"],
            "turn_id": chat_data["turn_id"],
            "rating": "up",
        },
    )
    saved_feedback = json.loads(feedback_path.read_text(encoding="utf-8").strip())

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["rating"] == "up"
    assert saved_feedback == {
        "feedback_id": response.json()["feedback_id"],
        "created_at": saved_feedback["created_at"],
        "session_id": chat_data["session_id"],
        "turn_id": chat_data["turn_id"],
        "rating": "up",
    }


def test_agent_upstream_http_client_uses_five_second_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("google.adk")
    import services.agent_service.main as agent_service

    monkeypatch.setenv("ADK_SESSION_DB_URL", "sqlite+aiosqlite:///:memory:")
    observed: dict[str, object] = {}

    def make_http_client(**kwargs):
        observed.update(kwargs)
        return httpx.AsyncClient(**kwargs)

    test_app = agent_service.create_app(
        agent_factory=lambda _client, _rag_url, _webhook_url: object(),
        session_service_factory=object,
        runner_factory=lambda _agent, _session_service: object(),
        http_client_factory=make_http_client,
    )
    with TestClient(test_app):
        timeout = observed["timeout"]
        assert isinstance(timeout, httpx.Timeout)
        assert timeout.connect == timeout.read == timeout.write == timeout.pool == 5.0


@pytest.mark.parametrize(
    ("failure", "status_code", "detail"),
    [
        (
            httpx.ReadTimeout("timed out"),
            504,
            "A dependent service timed out",
        ),
        (
            httpx.ConnectError("unavailable"),
            502,
            "A dependent service request failed",
        ),
    ],
)
def test_agent_chat_returns_clean_json_for_upstream_errors(
    agent_client,
    failure: httpx.HTTPError,
    status_code: int,
    detail: str,
) -> None:
    client, runner = agent_client

    async def fail_request(**_kwargs):
        raise failure
        yield

    runner.run_async = fail_request
    response = client.post("/chat", json={"message": "Search the knowledge base"})

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}
    assert_process_time_header(response)


def test_agent_chat_rejects_extra_fields(agent_client) -> None:
    client, _runner = agent_client

    response = client.post(
        "/chat",
        json={"message": "Hello", "unexpected": True},
    )

    assert response.status_code == 422


def test_agent_factory_wires_async_rag_and_slack_tools() -> None:
    pytest.importorskip("google.adk")
    import httpx

    import services.agent_service.main as agent_service
    from services.agent_service.cache import InMemoryResponseCache
    from services.agent_service.retries import RetryingLlm

    cache = InMemoryResponseCache()

    def unused_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    async def build_agent():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(unused_handler)
        ) as client:
            return agent_service._build_agent(
                client,
                "http://rag-service:8001",
                None,
                response_cache=cache,
            )

    root_agent = asyncio.run(build_agent())
    specialists = {agent.name: agent for agent in root_agent.sub_agents}

    assert root_agent.name == "support_agent"
    assert isinstance(root_agent.model, RetryingLlm)
    assert root_agent.before_model_callback is not None
    assert root_agent.after_model_callback is not None
    assert [tool.__name__ for tool in specialists["knowledge_agent"].tools] == [
        "search_knowledge_base"
    ]
    assert [tool.__name__ for tool in specialists["escalation_agent"].tools] == [
        "create_support_ticket"
    ]


@pytest.mark.anyio
async def test_rag_async_client_health_retrieve_and_swagger_docs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.documents import Document

    vectorstore = Mock()
    document = Document(
        page_content="Use the company identity portal.",
        metadata={
            "source_filename": "identity.md",
            "section": "Identity",
            "chunk_id": "identity.md::c0",
        },
    )
    monkeypatch.setattr(
        rag_service,
        "query_vectorstore",
        lambda *_args, **_kwargs: [(document, 0.125)],
    )
    test_app = rag_service.create_app(
        embedding_factory=Mock(return_value=object()),
        vectorstore_factory=Mock(return_value=vectorstore),
    )

    async with test_app.router.lifespan_context(test_app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=test_app),
        base_url="http://testserver",
    ) as client:
        health = await client.get("/health")
        retrieve = await client.post(
            "/retrieve",
            json={"query": "identity portal"},
        )
        docs = await client.get("/docs")

    assert health.status_code == 200
    assert retrieve.status_code == 200
    assert retrieve.json()["results"][0]["source_filename"] == "identity.md"
    assert docs.status_code == 200
    assert "swagger-ui" in docs.text.lower()


@pytest.mark.anyio
async def test_agent_async_client_health_chat_and_swagger_docs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("google.adk")
    from google.genai import types

    import services.agent_service.main as agent_service

    monkeypatch.setenv("ADK_SESSION_DB_URL", "sqlite+aiosqlite:///:memory:")

    class AsyncFakeRunner:
        async def run_async(self, **_kwargs):
            yield SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Async support reply")],
                ),
                is_final_response=lambda: True,
            )

    test_app = agent_service.create_app(
        agent_factory=lambda _client, _rag_url, _webhook_url: object(),
        runner_factory=lambda _agent, _session_service: AsyncFakeRunner(),
    )

    async with test_app.router.lifespan_context(test_app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=test_app),
        base_url="http://testserver",
    ) as client:
        health = await client.get("/health")
        chat = await client.post("/chat", json={"message": "Hello"})
        docs = await client.get("/docs")
        openapi = await client.get("/openapi.json")

    assert health.status_code == 200
    assert chat.status_code == 200
    assert chat.json()["answer"] == "Async support reply"
    assert chat.json()["citations"] == []
    assert chat.json()["ticket_ids"] == []
    assert docs.status_code == 200
    assert "swagger-ui" in docs.text.lower()
    assert openapi.status_code == 200
    assert "/chat" in openapi.json()["paths"]
    assert "/feedback" in openapi.json()["paths"]


def test_pdf_page_through_chat(rag_client, agent_client, monkeypatch):
    from io import BytesIO

    from google.genai import types

    from ui.pdf_upload import pdf_documents

    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    stream = BytesIO()
    pdf = canvas.Canvas(stream)
    for line in ("Introduction", "", "VPN recovery codeword is Orchid"):
        if line:
            pdf.drawString(50, 600, line)
        pdf.showPage()
    pdf.save()
    pages = pdf_documents("guide.pdf", stream.getvalue())
    rag, store, *_ = rag_client
    response = rag.post("/ingest", json={"documents": pages})
    assert response.status_code == 200
    indexed = store.add_documents.call_args.kwargs
    assert len(set(indexed["ids"])) == 2

    def lookup(store, query, **kwargs):
        return [(doc, 0.1) for doc in indexed["documents"] if query in doc.page_content]

    monkeypatch.setattr(rag_service, "query_vectorstore", lookup)
    hits = rag.post("/retrieve", json={"query": "VPN"}).json()
    assert len(hits["results"]) == 1
    chat, runner = agent_client

    async def replay(**kwargs):
        tool = types.FunctionResponse(
            name="investigate_issue", response={"evidence": [hits, hits]}
        )
        yield SimpleNamespace(
            content=types.Content(role="tool", parts=[types.Part(function_response=tool)]),
            is_final_response=lambda: False,
        )
        yield SimpleNamespace(
            content=types.Content(role="model", parts=[types.Part(text="Orchid")]),
            is_final_response=lambda: True,
        )

    runner.run_async = replay
    reply = chat.post("/chat", json={"message": "VPN recovery codeword?"})
    assert reply.status_code == 200
    assert reply.json()["citations"] == [{
        "source_filename": "guide.pdf",
        "section": "Page 3",
        "chunk_id": hits["results"][0]["chunk_id"],
    }]



@pytest.mark.parametrize("sections", [("Page 1", "Page 1"), (None, "Page 2"), ("Page 1", None)])
def test_repeated_pdf_requires_distinct_pages(rag_client, sections):
    client, store, *_ = rag_client
    documents = [
        {"source_filename": "guide.pdf", "section": section, "content": "Example"}
        for section in sections
    ]
    assert client.post("/ingest", json={"documents": documents}).status_code == 422
    store.add_documents.assert_not_called()
