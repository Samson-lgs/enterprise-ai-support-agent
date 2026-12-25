"""Trusted Streamlit gateway identity and server-side role mapping."""
import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path
import logging
import os
import secrets
from hashlib import sha256



def identity(issuer, subject):
    return sha256(f"{issuer}\0{subject}".encode()).hexdigest()


def role_for(principal):
    issuer = os.getenv("SUPPORT_OIDC_ISSUER", "")

    def member(variable):
        return any(
            subject.strip() and identity(issuer, subject.strip()) == principal
            for subject in os.getenv(variable, "").split(",")
        )

    if not issuer.startswith("https://") or not member("SUPPORT_ALLOWED_SUBJECTS"):
        return None
    if member("SUPPORT_ADMIN_SUBJECTS"):
        return "Admin"
    if member("SUPPORT_AGENT_SUBJECTS"):
        return "Support Agent"
    return "User"


def install_access(service, *, rag=False):
    from fastapi.responses import JSONResponse
    if not any(k in os.environ for k in (
        "SUPPORT_GATEWAY_KEY", "SUPPORT_OIDC_ISSUER", "SUPPORT_ALLOWED_SUBJECTS",
        "SUPPORT_ADMIN_SUBJECTS", "SUPPORT_AGENT_SUBJECTS",
    )):
        return
    gateway = os.getenv("SUPPORT_GATEWAY_KEY", "")
    if len(gateway) < 32 or not os.getenv("SUPPORT_OIDC_ISSUER", "").startswith("https://"):
        raise ValueError("Configure SUPPORT_GATEWAY_KEY and SUPPORT_OIDC_ISSUER")

    # Mount the parent directory on persistent local storage in containers.
    db = Path(os.getenv("SUPPORT_METRICS_DB", "~/.support-agent/metrics.sqlite3")).expanduser().resolve()
    db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scope = ("rag" if rag else "agent", os.environ["SUPPORT_OIDC_ISSUER"])
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS dashboard_counts (
            service TEXT, issuer TEXT, metric TEXT, total INTEGER NOT NULL,
            PRIMARY KEY(service, issuer, metric))""")
        conn.commit()

    def increment(metric):
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("""INSERT INTO dashboard_counts VALUES (?, ?, ?, 1)
                ON CONFLICT(service, issuer, metric) DO UPDATE SET total=total+1""",
                         (*scope, metric))

    def snapshot():
        with closing(sqlite3.connect(db)) as conn:
            rows = conn.execute("""SELECT metric, total FROM dashboard_counts
                WHERE service=? AND issuer=?""", scope)
            return {"denied": 0, "indexed": 0, "failed": 0, **dict(rows)}

    @service.get("/admin/summary", include_in_schema=False)
    async def summary():
        try:
            data = await asyncio.to_thread(snapshot)
        except sqlite3.Error:
            audit.exception("Dashboard read failed")
            return JSONResponse({"detail": "Metrics unavailable"}, status_code=503)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    audit = logging.getLogger("support.access")

    @service.middleware("http")
    async def authorize(request, call_next):
        path = request.scope["path"]
        supplied = request.headers.get("X-Support-Gateway", "")
        if not secrets.compare_digest(supplied.encode(), gateway.encode()):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        if rag and path == "/retrieve":
            # Internal Agent-to-RAG route on the private service network.
            return await call_next(request)
        principal = request.headers.get("X-Support-Principal", "")
        role = role_for(principal)
        if role:
            request.state.audit_actor = principal
        basic = not rag and path in {"/chat", "/feedback", "/approval"}
        status = path == "/health" and role == "Support Agent"
        if not role or not (basic or status or role == "Admin"):
            return JSONResponse({"detail": "Forbidden"}, status_code=403)
        request.state.principal = principal
        return await call_next(request)

    @service.middleware("http")
    async def record_access(request, call_next):
        path = request.scope["path"]
        route = path if path in {"/health", "/chat", "/feedback", "/approval",
                                 "/retrieve", "/ingest"} else "other"
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metric = None
            if status in (401, 403):
                metric = "denied"
            elif rag and route == "/ingest" and request.method == "POST":
                metric = "indexed" if 200 <= status < 300 else "failed"
            if metric:
                try:
                    await asyncio.to_thread(increment, metric)
                except sqlite3.Error:
                    audit.exception("Dashboard increment failed")
            if status in (401, 403) or route == "/ingest":
                audit.log(
                    logging.WARNING if status >= 400 else logging.INFO,
                    "access service=%s route=%s status=%d principal=%s",
                    "rag" if rag else "agent", route, status,
                    getattr(request.state, "audit_actor", "unknown"),
                )
