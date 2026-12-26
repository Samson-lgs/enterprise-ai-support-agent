"""Opt-in delivery of aggregate daily alerts. Never log transport exceptions."""
import json
import logging
import os
import re
import smtplib
import ssl
import time
from email.message import EmailMessage
from http.client import HTTPException, HTTPSConnection

log = logging.getLogger("support.notifications")


class Rejected(Exception):
    pass


class RateLimited(Rejected):
    pass


def slack(text):
    url = os.environ["SUPPORT_ALERT_SLACK_WEBHOOK"]
    match = re.fullmatch(r"https://hooks\.slack\.com(/services/[\w-]+/[\w-]+/[\w-]+)", url, re.ASCII)
    if not match:
        raise ValueError("Invalid Slack endpoint")
    conn = HTTPSConnection("hooks.slack.com", timeout=5, context=ssl.create_default_context())
    try:
        conn.request("POST", match[1], json.dumps({"text": text}), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 429:
            delay = int(response.getheader("Retry-After", "1"))
            if 0 <= delay <= 5:
                raise RateLimited(max(1, delay))
        if response.status in (400, 401, 403, 404, 410, 429):
            raise Rejected
        if response.status != 200 or response.read(64).strip() != b"ok":
            raise ValueError("Slack rejected notification")
    finally:
        conn.close()


def email(text):
    message = EmailMessage()
    message["Subject"] = "Support service daily alert"
    message["From"] = os.environ["SUPPORT_ALERT_FROM"]
    message["To"] = os.environ["SUPPORT_ALERT_TO"]
    message.set_content(text)
    smtp = smtplib.SMTP_SSL(os.environ["SUPPORT_ALERT_SMTP_HOST"], 465,
                          timeout=5, context=ssl.create_default_context())
    try:
        smtp.login(os.environ["SUPPORT_ALERT_SMTP_USER"], os.environ["SUPPORT_ALERT_SMTP_PASSWORD"])
        if smtp.send_message(message):
            raise ValueError("Partial delivery")
    finally:
        smtp.close()


def retry_delay(exc, attempt):
    if isinstance(exc, RateLimited):
        return max(exc.args[0], 2 ** (attempt - 1))
    if isinstance(exc, smtplib.SMTPRecipientsRefused):
        codes = [code for code, _ in exc.recipients.values()]
        if codes and all(400 <= code < 500 for code in codes):
            return 2 ** (attempt - 1)
    elif isinstance(exc, smtplib.SMTPResponseException) and 400 <= exc.smtp_code < 500:
        return 2 ** (attempt - 1)
    return None


def notify(service, metric, day, count, *, record=None, only=None):
    label = {"denied": "access denials", "failed": "indexing failures"}[metric]
    text = f"Support alert | {service} | {day} IST | {count} {label}. Review the admin dashboard."
    for channel, send in (("SLACK", slack), ("EMAIL", email)):
        if only and channel != only:
            continue
        if os.getenv(f"SUPPORT_ALERT_{channel}_ENABLED") != "1":
            continue
        for attempt in range(1, 4):
            delay = None
            try:
                send(text)
            except (Rejected, HTTPException, OSError, ValueError, KeyError, RuntimeError) as exc:
                if attempt < 3:
                    delay = retry_delay(exc, attempt)
                rejected = isinstance(exc, (Rejected, smtplib.SMTPRecipientsRefused,
                                             smtplib.SMTPDataError, smtplib.SMTPAuthenticationError,
                                             smtplib.SMTPSenderRefused))
                status = "retrying" if delay is not None else ("failed" if rejected else "unknown")
                log.warning("Alert delivery failed channel=%s service=%s attempt=%d", channel, service, attempt)
            else:
                status = "accepted"
                log.info("Alert accepted channel=%s service=%s", channel, service)
            if record:
                record(channel, metric, day, attempt, status)
            if delay is None:
                break
            time.sleep(delay)
