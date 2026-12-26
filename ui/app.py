"""Streamlit chat interface for the enterprise support services."""

from __future__ import annotations

import os
import secrets
import time

import requests
import streamlit as st

AGENT_SERVICE_URL = os.getenv(
    "AGENT_SERVICE_URL",
    "http://127.0.0.1:8002",
).rstrip("/")

st.set_page_config(page_title="Enterprise AI Support")
st.title("Enterprise AI Support")
st.caption("Ask a support question, review its sources, and rate the response.")

role = None
issuer = os.getenv("SUPPORT_OIDC_ISSUER")
if issuer is None and os.getenv("SUPPORT_ENV", "").lower() == "production":
    st.error("Production requires enterprise login.")
    st.stop()
if issuer is None and any(k in os.environ for k in (
    "SUPPORT_GATEWAY_KEY", "SUPPORT_AGENT_SUBJECTS", "SUPPORT_ADMIN_SUBJECTS",
    "SUPPORT_ALLOWED_SUBJECTS",
)):
    st.error("Missing SUPPORT_OIDC_ISSUER.")
    st.stop()
if issuer is not None:
    gateway = os.getenv("SUPPORT_GATEWAY_KEY", "")
    allowed = {v.strip() for v in os.getenv("SUPPORT_ALLOWED_SUBJECTS", "").split(",") if v.strip()}
    if not issuer.startswith("https://") or not allowed or len(gateway) < 32:
        st.error("Incomplete enterprise login configuration.")
        st.stop()
    if not st.user.is_logged_in:
        st.button("Sign in with your organization", on_click=st.login)
        st.stop()
    subject = st.user.get("sub")
    expiry = st.user.get("exp")
    if (st.user.get("iss") != issuer or subject not in allowed
            or not isinstance(expiry, int) or expiry <= time.time()):
        st.error("Access denied or session expired.")
        st.button("Sign out", on_click=st.logout)
        st.stop()
    from services.access import identity as principal_id
    from services.access import role_for
    principal = principal_id(issuer, subject)
    role = role_for(principal)
    st.sidebar.caption(f"Role · {role}")
    identity = (issuer, subject)
    if st.session_state.get("identity") != identity:
        st.session_state.clear()
        st.session_state.identity = identity
    st.sidebar.button("Sign out", on_click=st.logout)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "client_token" not in st.session_state:
    st.session_state.client_token = secrets.token_urlsafe(32)
client_headers = {"X-Client-Token": st.session_state.client_token}

if issuer is not None:
    client_headers["X-Support-Gateway"] = gateway
    client_headers["X-Support-Principal"] = principal

service_headers = client_headers if issuer is not None else {}


def forget_preferences():
    for key in ("preferences", "language", "detail", "platform"):
        st.session_state.pop(key, None)


if role == "Admin":
    @st.fragment(run_every=60)
    def admin_dashboard():
        if time.time() >= expiry:
            st.rerun()
            return
        with st.expander("Admin dashboard", expanded=True):
            st.caption("Totals across workers sharing the same database. Denied requests are counted separately from indexing failures.")
            days = st.radio("Daily trends · IST", (7, 30), format_func=lambda n: f"{n} days", horizontal=True)
            st.caption("History starts when tracking begins. Today is partial. Totals cover all time.")
            st.caption("Alerts refresh every 60 seconds while this dashboard is open. Daily counts reset at midnight IST.")
            st.button("Refresh dashboard")
            reports = {}
            for column, name, base in zip(st.columns(2), ("Agent", "Knowledge base"), (
                AGENT_SERVICE_URL, os.getenv("RAG_SERVICE_URL", "http://127.0.0.1:8001").rstrip("/")
            )):
                with column:
                    st.subheader(name)
                    try:
                        result = requests.get(f"{base}/admin/summary", params={"days": days}, headers=service_headers,
                                              timeout=3, allow_redirects=False)
                        result.raise_for_status()
                        data = result.json()
                        if not isinstance(data, dict) or not all(
                            type(data.get(k)) is int and data[k] >= 0
                            for k in ("denied", "indexed", "failed")
                        ):
                            raise ValueError
                    except (requests.RequestException, ValueError):
                        st.warning("Metrics unavailable")
                        continue
                    if data.get("queue"):
                        jobs = data["queue"]
                        st.caption(f"Notifications · {jobs.get('pending', 0)} queued · "
                                   f"{jobs.get('sending', 0)} in progress or interrupted · "
                                   f"{jobs.get('failed', 0) + jobs.get('rejected', 0)} failed · {jobs.get('unknown', 0)} unknown")
                    for job in data.get("recovery", []):
                        job_id = job["id"]
                        key = f"{name}-{job_id}"
                        st.caption(f"Rejected · {job['channel']} · {job['day']} · {job['metric']} · #{job_id}")
                        confirmed = st.checkbox("Confirm one retry to the configured destination", key="confirm-"+key)
                        if st.button("Requeue notification", disabled=not confirmed, key="retry-"+key) and confirmed:
                            try:
                                reply = requests.post(f"{base}/admin/recover/{job_id}", params={"confirmed": "true"},
                                                      headers=service_headers, timeout=5, allow_redirects=False)
                                if reply.status_code == 202:
                                    st.success("Queued. Refresh to see the latest status.")
                                else:
                                    st.warning("Job unavailable. Refresh the dashboard.")
                            except requests.RequestException:
                                st.warning("Could not confirm. Check history before retrying.")
                    if data.get("recoveries"):
                        st.caption("Latest manual retries · Admin IDs are shortened hashes")
                        st.dataframe(data["recoveries"], hide_index=True)
                    if data.get("history"):
                        st.caption("Latest 20 notification attempts · Accepted means provider acceptance only.")
                        st.dataframe(data["history"], hide_index=True)
                    for alert in data.get("alerts", []):
                        label = {"denied": "access denials", "failed": "indexing failures"}[alert["metric"]]
                        st.warning(f"Today (IST) · {alert['count']} {label} · Daily threshold {alert['limit']}")
                    st.metric("Denied requests", data["denied"])
                    if name == "Knowledge base":
                        st.metric("Successful indexing requests", data["indexed"])
                        st.metric("Failed indexing requests", data["failed"])
                    if data.get("daily"):
                        reports[name] = data["daily"]
                        import pandas as pd

                        frame = pd.DataFrame(data["daily"]).rename(columns={
                            "day": "Date", "denied": "Denied", "chats": "Completed chats",
                            "indexed": "Indexed", "failed": "Failed", "success": "Success %"
                        })
                        series = ["Completed chats", "Denied"] if name == "Agent" else ["Indexed", "Failed", "Denied"]
                        st.bar_chart(frame, x="Date", y=series, stack=False)
                        if name == "Knowledge base":
                            st.caption("Indexing success (%) · Excludes denied requests and days without attempts")
                            if frame["Success %"].notna().any():
                                st.scatter_chart(frame, x="Date", y="Success %")
                            else:
                                st.info("No indexing attempts in this period.")

            if len(reports) == 2:
                from services.reports import export_reports

                try:
                    csv_bytes, pdf_bytes = export_reports(reports["Agent"], reports["Knowledge base"], days)
                except (ValueError, KeyError, TypeError):
                    st.warning("Report unavailable. Refresh the dashboard.")
                else:
                    left, right = st.columns(2)
                    filename = f"support-analytics-{days}d"
                    left.download_button("Download CSV", csv_bytes, filename + ".csv", "text/csv", on_click="ignore")
                    right.download_button("Download PDF", pdf_bytes, filename + ".pdf", "application/pdf", on_click="ignore")
            else:
                st.caption("Downloads require daily data from both services.")

    admin_dashboard()

with st.sidebar:
    with st.expander("Agent memory"):
        st.caption("Optional defaults for new and current chats in this tab until the session ends.")
        with st.form("memory"):
            language = st.selectbox("Language", ["Auto", "Tamil", "English"], key="language")
            detail = st.selectbox("Answer length", ["Auto", "Brief", "Detailed"], key="detail")
            platform = st.selectbox("Device OS", ["Auto", "Windows", "macOS", "Linux", "Android", "iOS"], key="platform")
            if st.form_submit_button("Save preferences"):
                st.session_state.preferences = {"language": language, "detail": detail, "platform": platform}
        if st.session_state.get("preferences"):
            st.caption("Saved · " + " / ".join(st.session_state.preferences.values()))
            st.button("Forget preferences", on_click=forget_preferences)

    if os.getenv("ENABLE_PDF_UPLOAD") == "1" and role in (None, "Admin"):
        from pdf_upload import pdf_documents

        with st.expander("Add a PDF to shared knowledge"):
            st.caption("Trusted text PDFs only. Other users can find this content.")
            upload = st.file_uploader("PDF up to 5 MB and 20 pages", type=["pdf"])
            if upload and st.button("Index this PDF"):
                try:
                    pages = pdf_documents(upload.name, upload.getvalue())
                    url = os.getenv("RAG_SERVICE_URL", "http://127.0.0.1:8001")
                    result = requests.post(
                        url.rstrip("/") + "/ingest", headers=service_headers, allow_redirects=False, json={"documents": pages}, timeout=60
                    )
                    result.raise_for_status()
                    st.success(f"Indexed {len(pages)} pages with text.")
                except requests.RequestException:
                    st.error("Could not confirm indexing. Check the RAG service.")
                except ValueError as error:
                    st.error(str(error))

    if role != "User":
        st.subheader("Services")
    if role != "User" and st.button("Check service status"):
        services = (
            (
                "RAG service",
                os.getenv("RAG_SERVICE_URL", "http://127.0.0.1:8001").rstrip("/"),
            ),
            ("Agent service", AGENT_SERVICE_URL),
        )
        for name, base_url in services:
            try:
                response = requests.get(f"{base_url}/health", headers=service_headers, allow_redirects=False, timeout=3)
                response.raise_for_status()
                status = response.json()
            except requests.RequestException as exc:
                st.error(f"{name} is unavailable: {exc}")
            else:
                if status.get("status") == "ok":
                    st.success(f"{name} is available.")
                else:
                    st.warning(f"{name} returned an unexpected health response.")

    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            continue

        st.markdown(message["content"])
        if message["role"] != "assistant":
            continue

        citations = message.get("citations", [])
        if citations:
            with st.expander("Retrieved sources"):
                for citation in citations:
                    st.write(
                        f"{citation['source_filename']} — {citation['section']} "
                        f"({citation['chunk_id']})"
                    )

        ticket_ids = message.get("ticket_ids", [])
        if ticket_ids:
            st.success(f"Escalation ticket: {', '.join(ticket_ids)}")

        for proposal in message.get("pending_approvals", []):
            token = proposal["token"]
            st.write("Ticket request" if proposal.get("outcome") else "Ticket approval required")
            st.text(proposal["title"])
            st.text(proposal["description"])
            st.text("Priority: " + proposal["priority"])
            if proposal.get("outcome"):
                st.write(proposal["outcome"])
                continue
            approve_col, reject_col = st.columns(2)
            approved = approve_col.button("Approve", key=f"approve_{token}")
            rejected = reject_col.button("Reject", key=f"reject_{token}")
            if approved or rejected:
                try:
                    decision = requests.post(
                        f"{AGENT_SERVICE_URL}/approval",
                        headers=client_headers, allow_redirects=False,
                        json={"session_id": message["session_id"],
                              "token": token, "approved": approved},
                        timeout=15,
                    )
                    decision.raise_for_status()
                    result = decision.json()
                    proposal["outcome"] = (
                        result.get("message") or result.get("status", "Decision recorded")
                    )
                    if result.get("ticket_id"):
                        proposal["outcome"] += " — " + result["ticket_id"]
                except requests.RequestException:
                    proposal["outcome"] = "Decision could not be confirmed; check with support before retrying."
                st.rerun()

        turn_id = message.get("turn_id")
        session_id = message.get("session_id")
        if turn_id and session_id:
            if message.get("feedback_submitted"):
                st.caption("Thanks — your feedback was recorded.")
            else:
                rating = st.feedback("thumbs", key=f"feedback_{turn_id}")
                if rating is not None:
                    rating_value = "up" if rating == 1 else "down"
                    try:
                        feedback_response = requests.post(
                            f"{AGENT_SERVICE_URL}/feedback",
                            headers=client_headers, allow_redirects=False,
                            json={
                                "session_id": session_id,
                                "turn_id": turn_id,
                                "rating": rating_value,
                            },
                            timeout=5,
                        )
                        feedback_response.raise_for_status()
                    except requests.RequestException as exc:
                        st.error(f"Could not record feedback: {exc}")
                    else:
                        message["feedback_submitted"] = True
                        st.caption("Thanks — your feedback was recorded.")

prompt = st.chat_input("Ask a support question")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    payload = {"message": prompt}
    if st.session_state.get("preferences"):
        payload["preferences"] = st.session_state.preferences
    if st.session_state.session_id:
        payload["session_id"] = st.session_state.session_id

    try:
        response = requests.post(
            f"{AGENT_SERVICE_URL}/chat",
            headers=client_headers, allow_redirects=False,
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        chat_result = response.json()
    except requests.RequestException as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"Could not reach the Agent API: {exc}",
                "error": True,
            }
        )
    else:
        st.session_state.session_id = chat_result["session_id"]
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": chat_result["answer"],
                "session_id": chat_result["session_id"],
                "turn_id": chat_result["turn_id"],
                "citations": chat_result["citations"],
                "ticket_ids": chat_result["ticket_ids"],
                "pending_approvals": chat_result.get("pending_approvals", []),
            }
        )
    st.rerun()



