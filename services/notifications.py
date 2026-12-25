"""Opt-in delivery of aggregate daily alerts. Never log transport exceptions."""
import json
import logging
import os
import re
import smtplib
import ssl
from email.message import EmailMessage
from http.client import HTTPSConnection

log = logging.getLogger("support.notifications")


def slack(text):
    url = os.environ["SUPPORT_ALERT_SLACK_WEBHOOK"]
    match = re.fullmatch(r"https://hooks\.slack\.com(/services/[\w-]+/[\w-]+/[\w-]+)", url, re.ASCII)
    if not match:
        raise ValueError("Invalid Slack endpoint")
    conn = HTTPSConnection("hooks.slack.com", timeout=5, context=ssl.create_default_context())
    try:
        conn.request("POST", match[1], json.dumps({"text": text}), {"Content-Type": "application/json"})
        response = conn.getresponse()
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
    with smtplib.SMTP_SSL(os.environ["SUPPORT_ALERT_SMTP_HOST"], 465,
                          timeout=5, context=ssl.create_default_context()) as smtp:
        smtp.login(os.environ["SUPPORT_ALERT_SMTP_USER"], os.environ["SUPPORT_ALERT_SMTP_PASSWORD"])
        if smtp.send_message(message):
            raise ValueError("Recipient rejected")


def notify(service, metric, day, count):
    label = {"denied": "access denials", "failed": "indexing failures"}[metric]
    text = f"Support alert | {service} | {day} IST | {count} {label}. Review the admin dashboard."
    for channel, send in (("SLACK", slack), ("EMAIL", email)):
        if os.getenv(f"SUPPORT_ALERT_{channel}_ENABLED") != "1":
            continue
        try:
            send(text)
        except Exception:
            log.warning("Alert delivery failed channel=%s service=%s", channel, service)
        else:
            log.info("Alert accepted channel=%s service=%s", channel, service)
