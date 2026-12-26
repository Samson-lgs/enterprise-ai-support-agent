"""Trusted Streamlit gateway identity and server-side role mapping."""
import asyncio
import logging
import os
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path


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
    from fastapi import Request
    from fastapi.responses import JSONResponse

    from services import alert_queue
    if (os.getenv("SUPPORT_ENV", "").lower() == "production"
            and not os.getenv("SUPPORT_ALLOWED_SUBJECTS", "").strip()):
        raise ValueError("Production requires an explicit subject allowlist")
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
    def today():
        return datetime.now(timezone(timedelta(hours=5, minutes=30))).date()

    with closing(sqlite3.connect(db)) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS dashboard_counts (
            service TEXT, issuer TEXT, metric TEXT, total INTEGER NOT NULL,
            PRIMARY KEY(service, issuer, metric))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS dashboard_daily (
            service TEXT, issuer TEXT, day TEXT, metric TEXT, total INTEGER NOT NULL,
            PRIMARY KEY(service,issuer,day,metric))""")
        conn.execute("""INSERT OR IGNORE INTO dashboard_daily VALUES (?, ?, ?, 'start', 0)""",
                     (*scope, today().isoformat()))
        conn.execute("""CREATE TABLE IF NOT EXISTS alert_attempts (
            id INTEGER PRIMARY KEY, service TEXT, issuer TEXT, channel TEXT,
            metric TEXT, day TEXT, attempt INTEGER, status TEXT,
            recorded TEXT DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("""CREATE INDEX IF NOT EXISTS alert_scope
            ON alert_attempts(service, issuer, id)""")
        alert_queue.initialize(conn)
        conn.commit()

    def record_attempt(channel, metric, day, attempt, status):
        try:
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("""INSERT INTO alert_attempts
                    (service,issuer,channel,metric,day,attempt,status)
                    VALUES (?,?,?,?,?,?,?)""", (*scope, channel, metric, day, attempt, status))
        except sqlite3.Error:
            audit.exception("Could not save notification history")

    alert_queue.attach(service, db, scope, record_attempt)

    limits = {
        "denied": int(os.getenv("SUPPORT_ALERT_DENIED", "10")),
        "failed": int(os.getenv("SUPPORT_ALERT_FAILED", "3")),
    }
    if min(limits.values()) < 1:
        raise ValueError("Daily alert thresholds must be positive integers")

    def increment(metric):
        day = today().isoformat()
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("""INSERT INTO dashboard_daily VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(service,issuer,day,metric) DO UPDATE SET total=total+1""",
                         (*scope, day, metric))
            if metric == "chats":
                return
            conn.execute("""INSERT INTO dashboard_counts VALUES (?, ?, ?, 1)
                ON CONFLICT(service, issuer, metric) DO UPDATE SET total=total+1""",
                         (*scope, metric))

            if metric in limits:
                count = conn.execute("""SELECT total FROM dashboard_daily
                    WHERE service=? AND issuer=? AND day=? AND metric=?""",
                    (*scope, day, metric)).fetchone()[0]
                if count == limits[metric]:
                    alert_queue.enqueue(conn, scope, metric, day, count)
                    return day, count

    def snapshot(days):
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("BEGIN")
            rows = conn.execute("""SELECT metric, total FROM dashboard_counts
                WHERE service=? AND issuer=?""", scope)
            totals = {"denied": 0, "indexed": 0, "failed": 0, **dict(rows)}
            if not days:
                return totals
            end = today()
            start = conn.execute("""SELECT MIN(day) FROM dashboard_daily
                WHERE service=? AND issuer=?""", scope).fetchone()[0]
            first = max(start, (end - timedelta(days=days-1)).isoformat())
            daily = {}
            for offset in reversed(range(days)):
                day = (end - timedelta(days=offset)).isoformat()
                if day >= first:
                    daily[day] = {"day": day, "denied": 0, "chats": 0, "indexed": 0, "failed": 0}
            for day, metric, count in conn.execute("""SELECT day, metric, total FROM dashboard_daily
                    WHERE service=? AND issuer=? AND day BETWEEN ? AND ? AND metric!='start'""",
                    (*scope, first, end.isoformat())):
                daily[day][metric] = count
            for row in daily.values():
                attempts = row["indexed"] + row["failed"]
                row["success"] = round(100 * row["indexed"] / attempts, 1) if attempts else None
            current = daily.get(end.isoformat(), {})
            alerts = [
                {"metric": key, "count": current[key], "limit": limit}
                for key, limit in limits.items() if current.get(key, 0) >= limit
            ]
            history = conn.execute("""SELECT recorded, channel, metric, day, attempt, status
                FROM alert_attempts WHERE service=? AND issuer=? ORDER BY id DESC LIMIT 20""", scope)
            keys = ("UTC", "Channel", "Metric", "Day (IST)", "Attempt", "Status")
            queue = dict(conn.execute("""SELECT state, COUNT(*) FROM alert_jobs
                WHERE service=? AND issuer=? GROUP BY state""", scope))
            candidates = conn.execute("""SELECT id,channel,day,metric FROM alert_jobs
                WHERE service=? AND issuer=? AND state='rejected'
                AND id NOT IN (SELECT job_id FROM alert_recovery) ORDER BY id DESC""", scope)
            recovery = []
            for job_id, channel, day, metric in candidates:
                if channel in alert_queue.enabled():
                    recovery.append({"id": job_id, "channel": channel, "day": day, "metric": metric})
                if len(recovery) == 20:
                    break
            records = conn.execute("""SELECT r.recorded, j.id, j.channel, substr(r.actor,1,12), j.state
                FROM alert_recovery r JOIN alert_jobs j ON r.job_id=j.id
                WHERE j.service=? AND j.issuer=? ORDER BY r.recorded DESC, j.id DESC LIMIT 20""", scope)
            recoveries = [dict(zip(("UTC", "Job", "Channel", "Admin ID", "State"), row)) for row in records]
            return dict(totals, recoveries=recoveries, recovery=recovery, daily=list(daily.values()), alerts=alerts, queue=queue,
                        history=[dict(zip(keys, row)) for row in history])

    @service.post("/admin/recover/{job_id}", include_in_schema=False)
    async def recover(job_id: int, request: Request, confirmed: bool = False):
        if not confirmed or not 0 < job_id < 2**63:
            return JSONResponse({"detail": "Confirmation required"}, status_code=422)
        try:
            queued = await asyncio.to_thread(alert_queue.recover, db, scope, job_id, request.state.principal)
        except sqlite3.Error:
            return JSONResponse({"detail": "Queue unavailable"}, status_code=503)
        if not queued:
            return JSONResponse({"detail": "Job unavailable"}, status_code=409)
        return JSONResponse({"queued": True}, status_code=202)

    @service.get("/admin/summary", include_in_schema=False)
    async def summary(days: int = 0):
        if days not in (0, 7, 30):
            return JSONResponse({"detail": "Choose 7 or 30 days"}, status_code=422)
        try:
            data = await asyncio.to_thread(snapshot, days)
        except sqlite3.Error:
            audit.exception("Dashboard read failed")
            return JSONResponse({"detail": "Metrics unavailable"}, status_code=503)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    audit = logging.getLogger("support.access")

    @service.get("/ready", include_in_schema=False)
    async def readiness():
        resource = "vectorstore" if rag else "runner"
        ready = getattr(service.state, resource, None) is not None
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    @service.middleware("http")
    async def authorize(request, call_next):
        path = request.scope["path"]
        if path == "/ready" and request.method == "GET":
            return await call_next(request)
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
            elif not rag and route == "/chat" and request.method == "POST" and 200 <= status < 300:
                metric = "chats"
            if metric:
                try:
                    crossing = await asyncio.to_thread(increment, metric)
                    if crossing:
                        audit.warning("daily_threshold service=%s metric=%s day=%s count=%d",
                                      scope[0], metric, *crossing)
                except sqlite3.Error:
                    audit.exception("Dashboard increment failed")
            if status in (401, 403) or route == "/ingest":
                audit.log(
                    logging.WARNING if status >= 400 else logging.INFO,
                    "access service=%s route=%s status=%d principal=%s",
                    "rag" if rag else "agent", route, status,
                    getattr(request.state, "audit_actor", "unknown"),
                )
