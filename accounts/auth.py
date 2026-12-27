"""Accounts: sign up, log in, passwords, password reset by email, and saved settings."""
import hashlib
import hmac
import json
import re
import secrets
from contextlib import closing

from accounts import mailer
from accounts.db import audit, connect, init_db, now  # noqa: F401  (init_db is used by app.py)

ITERATIONS = 200_000                       # how many times the password is scrambled
USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,30}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 8
MAX_FAILED = 5                             # wrong passwords before the account is locked
LOCK_MINUTES = 15
RESET_MINUTES = 15                         # how long an emailed code works
RESET_MAX_TRIES = 5
LOGIN_ERROR = "Wrong username/email or password, or the account is temporarily locked."

DEFAULT_SETTINGS = {
    "currency": "€",
    "flat": 0.15,
    "peak_price": 0.22,
    "off_price": 0.10,
    "peak_start": 17,
    "peak_end": 21,
    "weekdays_only": True,
    "factor": 0.40,
    "baseload_reduction": 0.15,
    "peak_shift": 0.10,
    "seasonal_reduction": 0.08,
    "anomaly_recovery": 0.50,
}


# ---------------------------------------------------------------- helpers
def _hash(secret, salt_hex, iterations=ITERATIONS):
    return hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), bytes.fromhex(salt_hex), iterations).hex()


def _user(row):
    return {
        "id": row["id"], "username": row["username"], "email": row["email"],
        "role": row["role"], "must_change_password": bool(row["must_change_password"]),
    }


def _row(con, user_id):
    return con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def _password_ok(row, password):
    return hmac.compare_digest(_hash(password, row["salt"], row["iterations"]), row["password_hash"])


def check_new_password(password, username=""):
    """Return an error message, or None if the password is acceptable."""
    if len(password) < MIN_PASSWORD:
        return f"The password must have at least {MIN_PASSWORD} characters."
    if username and password.lower() == username.lower():
        return "The password must not be the same as the username."
    return None


def _set_password(con, user_id, new_password):
    salt = secrets.token_hex(16)
    con.execute(
        "UPDATE users SET password_hash = ?, salt = ?, iterations = ?, must_change_password = 0, "
        "failed_attempts = 0, locked_until = NULL WHERE id = ?",
        (_hash(new_password, salt), salt, ITERATIONS, user_id),
    )


# ---------------------------------------------------------------- sign up and login
def create_user(username, email, password):
    """Return (True, message) or (False, error message). The first account becomes the administrator."""
    username, email = username.strip(), email.strip().lower()
    if not USERNAME_RE.match(username):
        return False, "The username must have 3 to 30 characters: letters, numbers or underscore."
    if not EMAIL_RE.match(email):
        return False, "Enter a valid email address."
    problem = check_new_password(password, username)
    if problem:
        return False, problem
    with closing(connect()) as con:
        if con.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            return False, "That username is already taken."
        if con.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            return False, "That email is already used by another account."
        first = con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
    salt = secrets.token_hex(16)
    with closing(connect()) as con, con:
        cur = con.execute(
            "INSERT INTO users (username, email, password_hash, salt, iterations, role, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (username, email, _hash(password, salt), salt, ITERATIONS, "admin" if first else "user", now()),
        )
        new_id = cur.lastrowid
    audit("account_created", new_id, username, "first account, administrator" if first else "")
    message = "Account created. You can log in now."
    if first:
        message += " You are the first user, so you are the administrator."
    return True, message


def login(identifier, password):
    """Log in with a username or an email. Return (user, None) or (None, error message)."""
    identifier = identifier.strip()
    with closing(connect()) as con:
        row = con.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?", (identifier, identifier.lower())
        ).fetchone()
    if row is None:
        _hash(password, "00" * 16)               # same work as a real check, so timing does not reveal usernames
        audit("login_failed", None, identifier, "unknown user")
        return None, LOGIN_ERROR

    correct = _password_ok(row, password)
    if row["locked_until"] and row["locked_until"] > now():
        audit("login_blocked", row["id"], row["username"], "account locked")
        return None, LOGIN_ERROR                 # even a correct password does not work while locked

    if not correct:
        failed = row["failed_attempts"] + 1
        with closing(connect()) as con, con:
            if failed >= MAX_FAILED:
                con.execute("UPDATE users SET failed_attempts = 0, locked_until = ? WHERE id = ?",
                            (now(LOCK_MINUTES), row["id"]))
            else:
                con.execute("UPDATE users SET failed_attempts = ? WHERE id = ?", (failed, row["id"]))
        audit("login_failed", row["id"], row["username"], "wrong password")
        if failed >= MAX_FAILED:
            audit("account_locked", row["id"], row["username"], f"for {LOCK_MINUTES} minutes")
        return None, LOGIN_ERROR

    if not row["is_active"]:
        audit("login_disabled", row["id"], row["username"], "disabled account")
        return None, "This account has been disabled. Contact an administrator."

    with closing(connect()) as con, con:
        con.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL, last_login = ? WHERE id = ?",
                    (now(), row["id"]))
    audit("login", row["id"], row["username"])
    return _user(row), None


def get_session_user(user_id):
    """The current data of a logged-in user, or None if the account is gone or disabled."""
    with closing(connect()) as con:
        row = _row(con, user_id)
    if row is None or not row["is_active"]:
        return None
    return _user(row)


def get_user_info(user_id):
    with closing(connect()) as con:
        row = _row(con, user_id)
    if row is None:
        return None
    return {k: row[k] for k in ("username", "email", "role", "created_at", "last_login")}


# ---------------------------------------------------------------- account changes
def change_password(user_id, old_password, new_password):
    with closing(connect()) as con:
        row = _row(con, user_id)
    if row is None or not _password_ok(row, old_password):
        return False, "The current password is wrong."
    problem = check_new_password(new_password, row["username"])
    if problem:
        return False, problem
    if new_password == old_password:
        return False, "The new password must be different from the current one."
    with closing(connect()) as con, con:
        _set_password(con, user_id, new_password)
    audit("password_changed", user_id, row["username"])
    return True, "Password changed."


def update_email(user_id, password, new_email):
    new_email = new_email.strip().lower()
    with closing(connect()) as con:
        row = _row(con, user_id)
        if row is None or not _password_ok(row, password):
            return False, "The password is wrong."
        if not EMAIL_RE.match(new_email):
            return False, "Enter a valid email address."
        taken = con.execute("SELECT 1 FROM users WHERE email = ? AND id != ?", (new_email, user_id)).fetchone()
    if taken:
        return False, "That email is already used by another account."
    with closing(connect()) as con, con:
        con.execute("UPDATE users SET email = ? WHERE id = ?", (new_email, user_id))
    audit("email_changed", user_id, row["username"])
    return True, "Email updated."


def _active_admins(con):
    return con.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1").fetchone()[0]


def delete_user(user_id, password):
    with closing(connect()) as con:
        row = _row(con, user_id)
        if row is None or not _password_ok(row, password):
            return False, "The password is wrong."
        if row["role"] == "admin" and _active_admins(con) <= 1:
            return False, "You are the only administrator. Make another user an administrator first."
    with closing(connect()) as con, con:
        con.execute("DELETE FROM settings WHERE user_id = ?", (user_id,))
        con.execute("DELETE FROM password_resets WHERE user_id = ?", (user_id,))
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))
    audit("account_deleted", None, row["username"], "by the user")
    return True, "Account deleted."


# ---------------------------------------------------------------- forgot password (email code)
def request_password_reset(email):
    """Send a 6-digit code by email. Nothing is returned, so the page cannot be used to find out
    which emails have an account."""
    email = email.strip().lower()
    with closing(connect()) as con:
        row = con.execute("SELECT * FROM users WHERE email = ? AND is_active = 1", (email,)).fetchone()
        recent = None
        if row:
            recent = con.execute(
                "SELECT created_at FROM password_resets WHERE user_id = ?", (row["id"],)
            ).fetchone()
    if row is None:
        audit("reset_requested", None, email, "no account")
        return
    if recent and recent["created_at"] > now(-1):          # at most one code per minute
        return
    code = f"{secrets.randbelow(10**6):06d}"
    salt = secrets.token_hex(16)
    with closing(connect()) as con, con:
        con.execute(
            "INSERT OR REPLACE INTO password_resets (user_id, code_hash, salt, created_at, expires_at, attempts) "
            "VALUES (?, ?, ?, ?, ?, 0)",
            (row["id"], _hash(code, salt), salt, now(), now(RESET_MINUTES)),
        )
    try:
        mailer.send_email(
            email, "ECOCAST AI password reset code",
            f"Hello {row['username']},\n\nYour password reset code is {code}.\n"
            f"It works for {RESET_MINUTES} minutes. If you did not ask for it, ignore this email.\n",
        )
        audit("reset_requested", row["id"], row["username"], "code sent")
    except Exception as error:
        audit("reset_email_failed", row["id"], row["username"], type(error).__name__)


def confirm_password_reset(email, code, new_password):
    """Return (True, message) or (False, error message)."""
    email, code = email.strip().lower(), code.strip()
    bad = (False, "The code is wrong or has expired.")
    with closing(connect()) as con:
        row = con.execute("SELECT * FROM users WHERE email = ? AND is_active = 1", (email,)).fetchone()
        reset = con.execute("SELECT * FROM password_resets WHERE user_id = ?", (row["id"],)).fetchone() if row else None
    if row is None or reset is None:
        return bad
    problem = check_new_password(new_password, row["username"])
    if problem:
        return False, problem
    if reset["expires_at"] < now() or reset["attempts"] >= RESET_MAX_TRIES:
        with closing(connect()) as con, con:
            con.execute("DELETE FROM password_resets WHERE user_id = ?", (row["id"],))
        return bad
    if not hmac.compare_digest(_hash(code, reset["salt"]), reset["code_hash"]):
        with closing(connect()) as con, con:
            con.execute("UPDATE password_resets SET attempts = attempts + 1 WHERE user_id = ?", (row["id"],))
        audit("reset_failed", row["id"], row["username"], "wrong code")
        return bad
    with closing(connect()) as con, con:
        _set_password(con, row["id"], new_password)
        con.execute("DELETE FROM password_resets WHERE user_id = ?", (row["id"],))
    audit("password_reset", row["id"], row["username"], "by email code")
    return True, "Password changed. You can log in now."


# ---------------------------------------------------------------- saved settings
def load_settings(user_id):
    """The user's saved settings, filled in with defaults for anything missing."""
    with closing(connect()) as con:
        row = con.execute("SELECT data FROM settings WHERE user_id = ?", (user_id,)).fetchone()
    saved = json.loads(row["data"]) if row else {}
    return {**DEFAULT_SETTINGS, **{k: v for k, v in saved.items() if k in DEFAULT_SETTINGS}}


def save_settings(user_id, settings):
    clean = {k: settings[k] for k in DEFAULT_SETTINGS if k in settings}
    with closing(connect()) as con, con:
        con.execute(
            "INSERT INTO settings (user_id, data) VALUES (?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET data = excluded.data",
            (user_id, json.dumps(clean)),
        )
