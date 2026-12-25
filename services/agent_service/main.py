"""FastAPI application for Google ADK orchestration."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from collections.abc import Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.engine import make_url

from services.agent_service.approval import ApprovalStore, TicketProposal
from services.agent_service.cache import (
    ResponseCache,
    create_model_cache_callbacks,
    create_response_cache,
)

_approval_session = ContextVar("approval_session", default=None)
APP_NAME = "enterprise_support_agent"


AgentFactory = Callable[[httpx.AsyncClient, str, str | None], Agent]
SessionServiceFactory = Callable[[], BaseSessionService]
RunnerFactory = Callable[[Agent, BaseSessionService], Runner]
HttpClientFactory = Callable[..., httpx.AsyncClient]
ResponseCacheFactory = Callable[[], Awaitable[ResponseCache]]


class APIModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )


class Preferences(APIModel):
    language: Literal["Auto", "Tamil", "English"] = "Auto"
    detail: Literal["Auto", "Brief", "Detailed"] = "Auto"
    platform: Literal["Auto", "Windows", "macOS", "Linux", "Android", "iOS"] = "Auto"


_preferences = ContextVar("preferences", default=None)


class ChatRequest(APIModel):
    preferences: Preferences | None = None
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


class ChatCitation(APIModel):
    source_filename: str
    section: str
    chunk_id: str


class ChatResponse(APIModel):
    session_id: str
    turn_id: str
    answer: str
    citations: list[ChatCitation] = Field(default_factory=list)
    ticket_ids: list[str] = Field(default_factory=list)
    pending_approvals: list[dict[str, str]] = Field(default_factory=list)


class ApprovalRequest(APIModel):
    session_id: str
    token: str
    approved: bool


class FeedbackRequest(APIModel):
    session_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    turn_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    rating: Literal["up", "down"]


class FeedbackResponse(APIModel):
    status: Literal["ok"]
    feedback_id: str
    rating: Literal["up", "down"]


class HealthResponse(APIModel):
    service: Literal["agent_service"]
    status: Literal["ok"]
    ready: bool
    slack_webhook_configured: bool


def _function_result(response: object) -> Mapping[str, object]:
    if not isinstance(response, dict):
        return {}
    output = response.get("output")
    if isinstance(output, dict):
        return output
    return response


def _append_feedback(feedback_id: str, payload: FeedbackRequest) -> None:
    record = {
        "feedback_id": feedback_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "session_id": payload.session_id,
        "turn_id": payload.turn_id,
        "rating": payload.rating,
    }
    log_path = Path(os.getenv("SUPPORT_FEEDBACK_LOG", "data/support_feedback.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as feedback_file:
        feedback_file.write(json.dumps(record) + "\n")


def _create_session_service() -> DatabaseSessionService:
    db_url = os.getenv(
        "ADK_SESSION_DB_URL",
        "sqlite+aiosqlite:///data/agent_sessions.db",
    )
    parsed_url = make_url(db_url)
    if parsed_url.get_backend_name() == "sqlite" and parsed_url.database not in (
        None,
        ":memory:",
    ):
        Path(parsed_url.database).parent.mkdir(parents=True, exist_ok=True)
    return DatabaseSessionService(db_url=db_url)


def _build_agent(
    client: httpx.AsyncClient,
    rag_service_url: str,
    slack_webhook_url: str | None,
    response_cache: ResponseCache | None = None,
) -> Agent:
    from agents.support_agent.agent import build_support_agent
    from agents.support_agent.tools import (
        make_rag_service_search_tool,
    )
    from services.agent_service.retries import build_retrying_model

    before_model_callback, after_model_callback = (
        create_model_cache_callbacks(response_cache)
        if response_cache is not None
        else (None, None)
    )
    cached_before = before_model_callback

    async def with_preferences(callback_context, llm_request):
        from agents.support_agent.guardrails import before_model_callback as guard

        profile = _preferences.get()
        if profile:
            settings = ", ".join(
                f"{key}={value}" for key, value in profile.model_dump().items() if value != "Auto"
            )
            if settings:
                llm_request.append_instructions([
                    f"User preferences unless overridden in this turn: {settings}."
                ])
        if cached_before:
            return await cached_before(callback_context, llm_request)
        return guard(callback_context, llm_request)

    async def create_support_ticket(title: str, description: str, priority: str = 'normal') -> dict:
        """Propose a ticket for explicit user approval; never execute it."""
        context = _approval_session.get()
        if context is None:
            return {'status': 'approval_required'}
        store, session_id, proposals = context
        proposal = TicketProposal(title, description, priority)
        token = store.propose(session_id, proposal)
        proposals.append({'token': token, 'title': title, 'description': description, 'priority': priority})
        return {'status': 'approval_required'}

    return build_support_agent(
        search_tool=make_rag_service_search_tool(client, rag_service_url),
        ticket_tool=create_support_ticket,
        model_factory=build_retrying_model,
        before_model_callback_override=with_preferences,
        after_model_callback_override=after_model_callback,
    )


def create_app(
    *,
    agent_factory: AgentFactory | None = None,
    session_service_factory: SessionServiceFactory | None = None,
    runner_factory: RunnerFactory | None = None,
    http_client_factory: HttpClientFactory | None = None,
    response_cache_factory: ResponseCacheFactory | None = None,
) -> FastAPI:
    load_dotenv()
    create_session_service = session_service_factory or _create_session_service
    create_runner = runner_factory or (
        lambda agent, session_service: Runner(
            agent=agent,
            app_name=APP_NAME,
            session_service=session_service,
        )
    )
    create_http_client = http_client_factory or httpx.AsyncClient
    create_cache = response_cache_factory or create_response_cache
    rag_service_url = os.getenv(
        "RAG_SERVICE_URL",
        "http://127.0.0.1:8001",
    ).rstrip("/")
    slack_webhook_url = os.getenv("SLACK_INCOMING_WEBHOOK_URL", "").strip() or None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        client = create_http_client(timeout=httpx.Timeout(5.0))
        session_service: BaseSessionService | None = None
        response_cache: ResponseCache | None = None
        try:
            session_service = create_session_service()
            if isinstance(session_service, DatabaseSessionService):
                await session_service.prepare_tables()
            response_cache = await create_cache()
            if agent_factory is None:
                agent = _build_agent(
                    client,
                    rag_service_url,
                    slack_webhook_url,
                    response_cache,
                )
            else:
                agent = agent_factory(client, rag_service_url, slack_webhook_url)
            application.state.session_service = session_service
            application.state.runner = create_runner(agent, session_service)
            db = make_url(os.getenv("ADK_SESSION_DB_URL", "sqlite+aiosqlite:///data/agent_sessions.db"))
            path = ":memory:" if db.database == ":memory:" else "data/approvals.db"
            path = os.getenv("APPROVAL_DB_PATH", path)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            application.state.approvals = ApprovalStore(database=path)
            application.state.http_client = client
            application.state.response_cache = response_cache
            yield
        finally:
            if hasattr(application.state, "approvals"):
                application.state.approvals.close()
            application.state.runner = None
            application.state.session_service = None
            application.state.response_cache = None
            if response_cache is not None:
                await response_cache.close()
            await client.aclose()
            if isinstance(session_service, DatabaseSessionService):
                await session_service.db_engine.dispose()

    service = FastAPI(
        title="Enterprise Support Agent Service",
        description="HTTP orchestration API for the Google ADK support agent.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @service.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        started_at = perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time"] = f"{perf_counter() - started_at:.6f}"
        return response

    @service.get("/health", response_model=HealthResponse, tags=["health"])
    def health(request: Request) -> HealthResponse:
        """Return readiness status without exposing webhook credentials."""
        return HealthResponse(
            service="agent_service",
            status="ok",
            ready=request.app.state.runner is not None,
            slack_webhook_configured=slack_webhook_url is not None,
        )

    @service.post("/chat", response_model=ChatResponse, tags=["chat"])
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        """Run one conversational turn through the ADK root agent."""
        session_service: BaseSessionService = request.app.state.session_service
        runner: Runner = request.app.state.runner
        session_id = payload.session_id or uuid4().hex

        if payload.session_id is None:
            await session_service.create_session(
                app_name=APP_NAME,
                user_id=request.state.owner,
                session_id=session_id,
            )
        else:
            session = await session_service.get_session(
                app_name=APP_NAME,
                user_id=request.state.owner,
                session_id=session_id,
            )
            if session is None:
                raise HTTPException(status_code=404, detail="Session not found")

        final_text: str | None = None
        citations: dict[tuple[str, str, str], ChatCitation] = {}
        ticket_ids: list[str] = []
        turn_id = uuid4().hex
        proposals = []
        preference_token = _preferences.set(payload.preferences)
        context_token = _approval_session.set((request.app.state.approvals, request.state.owner + ":" + session_id, proposals))
        try:
            async for event in runner.run_async(
                user_id=request.state.owner,
                session_id=session_id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text=payload.message)],
                ),
            ):
                if event.content is None:
                    continue
                if event.is_final_response():
                    text_parts = [
                        part.text for part in event.content.parts or [] if part.text
                    ]
                    final_text = "\n".join(text_parts).strip()
                for part in event.content.parts or []:
                    function_response = part.function_response
                    if function_response is None:
                        continue
                    result = _function_result(function_response.response)
                    if function_response.name in ("search_knowledge_base", "investigate_issue"):
                        raw_results = result.get("results")
                        if function_response.name == "investigate_issue":
                            batches = result.get("evidence")
                            if not isinstance(batches, list):
                                continue
                            raw_results = [
                                row for batch in batches
                                if isinstance(batch, dict)
                                and isinstance(batch.get("results"), list)
                                for row in batch["results"]
                            ]
                        if not isinstance(raw_results, list):
                            continue
                        for item in raw_results:
                            if not isinstance(item, dict):
                                continue
                            source_filename = item.get("source_filename")
                            section = item.get("section")
                            chunk_id = item.get("chunk_id")
                            if (
                                not isinstance(source_filename, str)
                                or not isinstance(section, str)
                                or not isinstance(chunk_id, str)
                                or not source_filename
                                or not section
                                or not chunk_id
                            ):
                                continue
                            key = (source_filename, section, chunk_id)
                            citations[key] = ChatCitation(
                                source_filename=source_filename,
                                section=section,
                                chunk_id=chunk_id,
                            )
                    elif function_response.name == "create_support_ticket":
                        ticket_id = result.get("ticket_id")
                        if isinstance(ticket_id, str) and ticket_id not in ticket_ids:
                            ticket_ids.append(ticket_id)
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=504,
                detail="A dependent service timed out",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail="A dependent service request failed",
            ) from exc

        finally:
            _preferences.reset(preference_token)
            _approval_session.reset(context_token)

        if not final_text:
            raise HTTPException(
                status_code=502,
                detail="The support agent did not return a final text response",
            )
        return ChatResponse(
            session_id=session_id,
            turn_id=turn_id,
            answer=final_text,
            citations=list(citations.values()),
            ticket_ids=ticket_ids,
            pending_approvals=proposals,
        )

    @service.post("/approval", tags=["chat"])
    async def decide_approval(payload: ApprovalRequest, request: Request):
        from agents.support_agent.tools import make_slack_ticket_tool
        try:
            proposal = request.app.state.approvals.decide(
                request.state.owner + ":" + payload.session_id, payload.token, payload.approved
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Approval unavailable") from exc
        if proposal is None:
            return {"status": "rejected"}
        execute = make_slack_ticket_tool(request.app.state.http_client, slack_webhook_url)
        return await execute(proposal.title, proposal.description, proposal.priority)

    @service.post("/feedback", response_model=FeedbackResponse, tags=["feedback"])
    async def feedback(
        payload: FeedbackRequest,
        request: Request,
    ) -> FeedbackResponse:
        """Persist a thumbs-up or thumbs-down rating for a completed session."""
        session_service: BaseSessionService = request.app.state.session_service
        session = await session_service.get_session(
            app_name=APP_NAME,
            user_id=request.state.owner,
            session_id=payload.session_id,
        )
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        feedback_id = uuid4().hex
        await asyncio.to_thread(_append_feedback, feedback_id, payload)
        return FeedbackResponse(
            status="ok",
            feedback_id=feedback_id,
            rating=payload.rating,
        )

    gateway = os.getenv("SUPPORT_GATEWAY_KEY", "")
    enterprise = "SUPPORT_OIDC_ISSUER" in os.environ or "SUPPORT_GATEWAY_KEY" in os.environ
    if enterprise and len(gateway) < 32:
        raise ValueError("Enterprise mode requires a strong SUPPORT_GATEWAY_KEY")

    @service.middleware("http")
    async def bind_client(request: Request, call_next):
        if enterprise and request.url.path != "/health":
            supplied = request.headers.get("X-Support-Gateway", "")
            if not secrets.compare_digest(supplied.encode(), gateway.encode()):
                from fastapi.responses import JSONResponse
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        key = request.headers.get("X-Client-Token") or request.cookies.get("support_client")
        new = not key or len(key) < 32
        if new:
            key = secrets.token_urlsafe(32)
        request.state.owner = sha256(key.encode()).hexdigest()
        response = await call_next(request)
        if new and request.url.path == "/chat" and response.status_code == 200:
            response.set_cookie("support_client", key, httponly=True, samesite="strict",
                                secure=request.url.scheme == "https")
        return response

    return service


app = create_app()


