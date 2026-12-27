"""Test the email settings in .streamlit/secrets.toml. Run:  python smtp_test.py"""
import smtplib
import ssl
import tomllib
from email.message import EmailMessage
from pathlib import Path

path = Path(__file__).resolve().parent / ".streamlit" / "secrets.toml"
print("Reading", path)
if not path.exists():
    raise SystemExit("PROBLEM: the file .streamlit\\secrets.toml was not found.")
try:
    cfg = tomllib.loads(path.read_text(encoding="utf-8")).get("smtp", {})
except Exception as e:
    raise SystemExit(f"PROBLEM: secrets.toml has a typing mistake: {e}")

for key in ("host", "port", "username", "password", "sender"):
    if not cfg.get(key):
        raise SystemExit(f"PROBLEM: '{key}' is missing in the [smtp] section.")
password = str(cfg["password"])
print("host    :", cfg["host"], "| port:", cfg["port"])
print("username:", cfg["username"])
print("sender  :", cfg["sender"])
print("password: %d characters%s" % (len(password), " (it contains spaces: remove them in secrets.toml)" if " " in password else ""))

msg = EmailMessage()
msg["From"], msg["To"], msg["Subject"] = cfg["sender"], cfg["sender"], "ECOCAST AI email test"
msg.set_content("If you can read this, email sending works.")
try:
    port = int(cfg["port"])
    context = ssl.create_default_context()
    if port == 465:
        server = smtplib.SMTP_SSL(cfg["host"], port, context=context, timeout=20)
    else:
        server = smtplib.SMTP(cfg["host"], port, timeout=20)
        server.starttls(context=context)
    with server:
        server.login(cfg["username"], password)
        server.send_message(msg)
    print("\nOK: the email was sent to", cfg["sender"], "- check that inbox (and Spam).")
except smtplib.SMTPAuthenticationError as e:
    print("\nPROBLEM: Gmail refused the username or password.", e.smtp_code, "\nCheck the app password (16 letters, made for this same Gmail account) and that 2-Step Verification is on.")
except Exception as e:
    print("\nPROBLEM:", type(e).__name__, "-", e)
