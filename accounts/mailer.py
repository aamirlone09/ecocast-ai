"""Sends emails through an SMTP server (for example a Gmail account with an app password).

Settings come from environment variables ECOCAST_SMTP_HOST, _PORT, _USERNAME, _PASSWORD, _SENDER
or from a [smtp] section in .streamlit/secrets.toml.
"""
import os
import smtplib
import ssl
from email.message import EmailMessage

KEYS = ("host", "port", "username", "password", "sender")


def _config():
    cfg = {k: os.environ.get(f"ECOCAST_SMTP_{k.upper()}") for k in KEYS}
    if not cfg["host"]:
        try:
            import streamlit as st

            section = st.secrets.get("smtp")
            if section:
                cfg = {k: section.get(k) for k in KEYS}
        except Exception:
            pass
    return cfg


def is_configured():
    cfg = _config()
    return bool(cfg.get("host") and cfg.get("sender"))


def send_email(to, subject, body):
    cfg = _config()
    port = int(cfg.get("port") or 587)
    msg = EmailMessage()
    msg["From"] = cfg["sender"]
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    context = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(cfg["host"], port, context=context, timeout=20) as server:
            if cfg.get("username"):
                server.login(cfg["username"], cfg["password"])
            server.send_message(msg)
    else:
        with smtplib.SMTP(cfg["host"], port, timeout=20) as server:
            server.starttls(context=context)
            if cfg.get("username"):
                server.login(cfg["username"], cfg["password"])
            server.send_message(msg)
