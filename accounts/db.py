"""Database layer: connection, tables, upgrades and the activity log."""
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path


def db_path():
    # ECOCAST_DB lets tests use a different file
    default = Path(__file__).resolve().parent.parent / "database" / "users.db"
    return Path(os.environ.get("ECOCAST_DB", default))


def connect():
    con = sqlite3.connect(db_path())
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def now(minutes=0):
    """Current UTC time as text, optionally some minutes in the future."""
    t = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    return t.strftime("%Y-%m-%d %H:%M:%S")


# columns added after the first version of the users table
NEW_USER_COLUMNS = [
    ("email", "TEXT"),
    ("role", "TEXT NOT NULL DEFAULT 'user'"),
    ("is_active", "INTEGER NOT NULL DEFAULT 1"),
    ("must_change_password", "INTEGER NOT NULL DEFAULT 0"),
    ("failed_attempts", "INTEGER NOT NULL DEFAULT 0"),
    ("locked_until", "TEXT"),
]


def init_db():
    """Create the tables if they do not exist and upgrade an older database."""
    db_path().parent.mkdir(parents=True, exist_ok=True)
    with closing(connect()) as con, con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS users (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                   password_hash TEXT NOT NULL,
                   salt TEXT NOT NULL,
                   iterations INTEGER NOT NULL,
                   created_at TEXT NOT NULL,
                   last_login TEXT)"""
        )
        existing = {r["name"] for r in con.execute("PRAGMA table_info(users)")}
        for name, ddl in NEW_USER_COLUMNS:
            if name not in existing:
                con.execute(f"ALTER TABLE users ADD COLUMN {name} {ddl}")
        con.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email COLLATE NOCASE) WHERE email IS NOT NULL"
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS settings (
                   user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                   data TEXT NOT NULL)"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS password_resets (
                   user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                   code_hash TEXT NOT NULL,
                   salt TEXT NOT NULL,
                   created_at TEXT NOT NULL,
                   expires_at TEXT NOT NULL,
                   attempts INTEGER NOT NULL DEFAULT 0)"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS audit_log (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   ts TEXT NOT NULL,
                   user_id INTEGER,
                   username TEXT,
                   action TEXT NOT NULL,
                   detail TEXT)"""
        )
        # an upgraded database must have at least one administrator
        has_admin = con.execute("SELECT 1 FROM users WHERE role = 'admin' LIMIT 1").fetchone()
        if not has_admin:
            con.execute("UPDATE users SET role = 'admin' WHERE id = (SELECT MIN(id) FROM users)")


def audit(action, user_id=None, username=None, detail=""):
    """Write one line in the activity log."""
    with closing(connect()) as con, con:
        con.execute(
            "INSERT INTO audit_log (ts, user_id, username, action, detail) VALUES (?, ?, ?, ?, ?)",
            (now(), user_id, username, action, detail),
        )
