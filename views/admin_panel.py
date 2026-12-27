import plotly.express as px
import streamlit as st

from accounts import admin, auth, mailer

me = auth.get_session_user(st.session_state["user"]["id"])
if not me or me["role"] != "admin":
    st.error("This page is only for administrators.")
    st.stop()
admin_id = me["id"]

st.title("Admin Panel")

tab_over, tab_users, tab_log = st.tabs(["Overview", "Users", "Activity log"])

# ---------------- Overview ----------------
with tab_over:
    s = admin.stats(admin_id)
    c1, c2, c3 = st.columns(3)
    c1.metric("Users", s["users"])
    c2.metric("Active users", s["active"])
    c3.metric("Administrators", s["admins"])
    c4, c5, c6 = st.columns(3)
    c4.metric("Locked now", s["locked"])
    c5.metric("Logins, last 7 days", s["logins_7d"])
    c6.metric("Failed logins, last 24 hours", s["failed_24h"])

    if len(s["per_day"]):
        fig = px.bar(s["per_day"], x="day", y="logins", title="Logins per day (last 14 days)")
        fig.update_traces(marker_color="#F26A1B")
        fig.update_layout(xaxis_title="Day (UTC)", yaxis_title="Logins")
        st.plotly_chart(fig, width="stretch")

    if mailer.is_configured():
        st.success("Email sending is set up. Users can reset their password with an emailed code.")
    else:
        st.warning("Email sending is not set up. Users cannot get reset codes by email, "
                   "so reset their password in the Users tab.")

# ---------------- Users ----------------
with tab_users:
    users = admin.list_users(admin_id)
    st.dataframe(
        users[["id", "username", "email", "role", "status", "created_at", "last_login"]],
        width="stretch", hide_index=True,
    )

    st.subheader("Manage a user")
    labels = {int(r.id): f"{r.username} ({r.role}, {r.status})" for r in users.itertuples()}
    chosen = st.selectbox("Choose a user", list(labels), format_func=lambda i: labels[i])
    row = users[users["id"] == chosen].iloc[0]

    a, b, c, d = st.columns(4)
    if row["is_active"]:
        if a.button("Disable account"):
            ok, msg = admin.set_active(admin_id, chosen, False)
            st.session_state["admin_msg"] = (ok, msg)
            st.rerun()
    else:
        if a.button("Enable account"):
            ok, msg = admin.set_active(admin_id, chosen, True)
            st.session_state["admin_msg"] = (ok, msg)
            st.rerun()
    if row["role"] == "admin":
        if b.button("Make normal user"):
            st.session_state["admin_msg"] = admin.set_role(admin_id, chosen, "user")
            st.rerun()
    else:
        if b.button("Make administrator"):
            st.session_state["admin_msg"] = admin.set_role(admin_id, chosen, "admin")
            st.rerun()
    if c.button("Unlock account"):
        st.session_state["admin_msg"] = admin.unlock(admin_id, chosen)
        st.rerun()
    if d.button("Reset password"):
        ok, result = admin.reset_password(admin_id, chosen)
        if ok:
            st.session_state["admin_temp"] = (row["username"], result)
        else:
            st.session_state["admin_msg"] = (False, result)
        st.rerun()

    if "admin_msg" in st.session_state:
        ok, msg = st.session_state.pop("admin_msg")
        (st.success if ok else st.error)(msg)
    if "admin_temp" in st.session_state:
        name, temp = st.session_state.pop("admin_temp")
        st.success(f"Temporary password for {name}. Give it to the user. It is shown only once.")
        st.code(temp)

    with st.expander("Delete this user"):
        sure = st.checkbox("I understand that this cannot be undone", key="del_sure")
        if st.button("Delete user permanently"):
            if not sure:
                st.error("Tick the box first.")
            else:
                st.session_state["admin_msg"] = admin.delete_user(admin_id, chosen)
                st.rerun()

# ---------------- Activity log ----------------
with tab_log:
    log = admin.get_audit_log(admin_id)
    kinds = ["All"] + sorted(log["action"].unique().tolist())
    pick = st.selectbox("Show", kinds)
    shown = log if pick == "All" else log[log["action"] == pick]
    st.dataframe(shown, width="stretch", hide_index=True)
    st.download_button("Download log (CSV)", log.to_csv(index=False), "activity_log.csv", "text/csv")
    st.caption("Times are in UTC. The log shows the latest 500 events.")
