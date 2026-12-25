"""Trusted Streamlit gateway identity and server-side role mapping."""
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

    counts = {"denied": 0, "indexed": 0, "failed": 0}

    @service.get("/admin/summary", include_in_schema=False)
    async def summary():
        return JSONResponse(dict(counts), headers={"Cache-Control": "no-store"})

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
            if status in (401, 403):
                counts["denied"] += 1
            elif rag and route == "/ingest" and request.method == "POST":
                counts["indexed" if 200 <= status < 300 else "failed"] += 1
            if status in (401, 403) or route == "/ingest":
                audit.log(
                    logging.WARNING if status >= 400 else logging.INFO,
                    "access service=%s route=%s status=%d principal=%s",
                    "rag" if rag else "agent", route, status,
                    getattr(request.state, "audit_actor", "unknown"),
                )
