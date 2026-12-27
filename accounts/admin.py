"""Administrator actions, the activity log and simple statistics."""
import secrets
from contextlib import closing

import pandas as pd

from accounts import auth
from accounts.db import audit, connect, now


def _admin(con, admin_id):
    row = con.execute(
        "SELECT * FROM users WHERE id = ? AND role = 'admin' AND is_active = 1", (admin_id,)
    ).fetchone()
    return row


def _target(con, user_id):
    return con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def _active_admins(con):
    return con.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1").fetchone()[0]


NOT_ALLOWED = (False, "Only an administrator can do this.")


def list_users(admin_id):
    with closing(connect()) as con:
        if not _admin(con, admin_id):
            return pd.DataFrame()
        rows = con.execute(
            "SELECT id, username, email, role, is_active, failed_attempts, locked_until, created_at, last_login "
            "FROM users ORDER BY id"
        ).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["status"] = df.apply(
            lambda r: "Disabled" if not r["is_active"]
            else ("Locked" if r["locked_until"] and r["locked_until"] > now() else "Active"), axis=1)
    return df


def set_active(admin_id, user_id, active):
    with closing(connect()) as con:
        me, target = _admin(con, admin_id), _target(con, user_id)
        if not me:
            return NOT_ALLOWED
        if target is None:
            return False, "User not found."
        if user_id == admin_id and not active:
            return False, "You cannot disable your own account."
        if not active and target["role"] == "admin" and _active_admins(con) <= 1:
            return False, "This is the only active administrator."
    with closing(connect()) as con, con:
        con.execute("UPDATE users SET is_active = ? WHERE id = ?", (1 if active else 0, user_id))
    audit("admin_enable_user" if active else "admin_disable_user", admin_id, me["username"], f"target={target['username']}")
    return True, f"{target['username']} is now {'enabled' if active else 'disabled'}."


def set_role(admin_id, user_id, role):
    if role not in ("admin", "user"):
        return False, "Unknown role."
    with closing(connect()) as con:
        me, target = _admin(con, admin_id), _target(con, user_id)
        if not me:
            return NOT_ALLOWED
        if target is None:
            return False, "User not found."
        if role == "user" and target["role"] == "admin" and _active_admins(con) <= 1:
            return False, "This is the only active administrator."
    with closing(connect()) as con, con:
        con.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
    audit("admin_set_role", admin_id, me["username"], f"target={target['username']} role={role}")
    return True, f"{target['username']} is now {'an administrator' if role == 'admin' else 'a normal user'}."


def reset_password(admin_id, user_id):
    """Give a user a temporary password. They must choose a new one at the next login.
    Returns (True, temporary_password) or (False, error)."""
    with closing(connect()) as con:
        me, target = _admin(con, admin_id), _target(con, user_id)
    if not me:
        return NOT_ALLOWED
    if target is None:
        return False, "User not found."
    temp = secrets.token_urlsafe(9)
    with closing(connect()) as con, con:
        auth._set_password(con, user_id, temp)
        con.execute("UPDATE users SET must_change_password = 1 WHERE id = ?", (user_id,))
    audit("admin_reset_password", admin_id, me["username"], f"target={target['username']}")
    return True, temp


def unlock(admin_id, user_id):
    with closing(connect()) as con:
        me, target = _admin(con, admin_id), _target(con, user_id)
    if not me:
        return NOT_ALLOWED
    if target is None:
        return False, "User not found."
    with closing(connect()) as con, con:
        con.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?", (user_id,))
    audit("admin_unlock_user", admin_id, me["username"], f"target={target['username']}")
    return True, f"{target['username']} is unlocked."


def delete_user(admin_id, user_id):
    with closing(connect()) as con:
        me, target = _admin(con, admin_id), _target(con, user_id)
        if not me:
            return NOT_ALLOWED
        if target is None:
            return False, "User not found."
        if user_id == admin_id:
            return False, "You cannot delete your own account here. Use Settings."
        if target["role"] == "admin" and _active_admins(con) <= 1:
            return False, "This is the only active administrator."
    with closing(connect()) as con, con:
        con.execute("DELETE FROM settings WHERE user_id = ?", (user_id,))
        con.execute("DELETE FROM password_resets WHERE user_id = ?", (user_id,))
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))
    audit("admin_delete_user", admin_id, me["username"], f"target={target['username']}")
    return True, f"{target['username']} was deleted."


def get_audit_log(admin_id, limit=500):
    with closing(connect()) as con:
        if not _admin(con, admin_id):
            return pd.DataFrame()
        rows = con.execute(
            "SELECT ts, username, action, detail FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=["ts", "username", "action", "detail"])


def stats(admin_id):
    with closing(connect()) as con:
        if not _admin(con, admin_id):
            return {}
        out = {
            "users": con.execute("SELECT COUNT(*) FROM users").fetchone()[0],
            "active": con.execute("SELECT COUNT(*) FROM users WHERE is_active = 1").fetchone()[0],
            "admins": _active_admins(con),
            "locked": con.execute("SELECT COUNT(*) FROM users WHERE locked_until > ?", (now(),)).fetchone()[0],
            "logins_7d": con.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'login' AND ts >= ?", (now(-7 * 24 * 60),)
            ).fetchone()[0],
            "failed_24h": con.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'login_failed' AND ts >= ?", (now(-24 * 60),)
            ).fetchone()[0],
        }
        per_day = con.execute(
            "SELECT substr(ts, 1, 10) AS day, COUNT(*) AS logins FROM audit_log "
            "WHERE action = 'login' AND ts >= ? GROUP BY day ORDER BY day", (now(-14 * 24 * 60),)
        ).fetchall()
    out["per_day"] = pd.DataFrame([dict(r) for r in per_day], columns=["day", "logins"])
    return out
