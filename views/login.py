import streamlit as st

from accounts import auth, mailer


def finish_login(user):
    st.session_state.pop("force_change", None)
    st.session_state["user"] = user
    st.rerun()


# ---------------- Forced password change (after an administrator reset) ----------------
if "force_change" in st.session_state:
    pending = st.session_state["force_change"]
    st.title("Choose a new password")
    st.info("An administrator gave you a temporary password. Choose your own password to continue.")
    with st.form("force_form"):
        n1 = st.text_input("New password", type="password", help=f"At least {auth.MIN_PASSWORD} characters.")
        n2 = st.text_input("Repeat the new password", type="password")
        go = st.form_submit_button("Save and continue", type="primary")
    if go:
        if n1 != n2:
            st.error("The two passwords are not the same.")
        else:
            ok, message = auth.change_password(pending["user"]["id"], pending["temp"], n1)
            if ok:
                finish_login(auth.get_session_user(pending["user"]["id"]))
            else:
                st.error(message)
    if st.button("Cancel"):
        st.session_state.pop("force_change")
        st.rerun()
    st.stop()

st.title("ECOCAST AI")
st.caption("Building energy forecasting and management")

tab_login, tab_new, tab_forgot = st.tabs(["Log in", "Create account", "Forgot password"])

# ---------------- Log in ----------------
with tab_login:
    with st.form("login_form"):
        who = st.text_input("Username or email")
        password = st.text_input("Password", type="password")
        go = st.form_submit_button("Log in", type="primary")
    if go:
        user, error = auth.login(who, password)
        if error:
            st.error(error)
        elif user["must_change_password"]:
            st.session_state["force_change"] = {"user": user, "temp": password}
            st.rerun()
        else:
            finish_login(user)

# ---------------- Create account ----------------
with tab_new:
    with st.form("signup_form"):
        new_name = st.text_input("Choose a username", help="3 to 30 characters: letters, numbers or underscore.")
        new_email = st.text_input("Email address")
        new_pw = st.text_input("Choose a password", type="password", help=f"At least {auth.MIN_PASSWORD} characters.")
        new_pw2 = st.text_input("Repeat the password", type="password")
        create = st.form_submit_button("Create account")
    if create:
        if new_pw != new_pw2:
            st.error("The two passwords are not the same.")
        else:
            ok, message = auth.create_user(new_name, new_email, new_pw)
            (st.success if ok else st.error)(message)

# ---------------- Forgot password ----------------
with tab_forgot:
    if not mailer.is_configured():
        st.info(
            "Email sending is not set up on this server, so a code cannot be sent. "
            "Ask an administrator to reset your password."
        )
    else:
        with st.form("request_form"):
            ask_email = st.text_input("Your account email")
            ask = st.form_submit_button("Send me a code")
        if ask:
            auth.request_password_reset(ask_email)
            st.session_state["reset_email"] = ask_email
            st.success("If an account with that email exists, a 6-digit code was sent. It works for "
                       f"{auth.RESET_MINUTES} minutes.")

        if "reset_email" in st.session_state:
            with st.form("confirm_form"):
                code = st.text_input("6-digit code")
                r1 = st.text_input("New password", type="password", key="reset_pw1")
                r2 = st.text_input("Repeat the new password", type="password", key="reset_pw2")
                done = st.form_submit_button("Change password", type="primary")
            if done:
                if r1 != r2:
                    st.error("The two passwords are not the same.")
                else:
                    ok, message = auth.confirm_password_reset(st.session_state["reset_email"], code, r1)
                    if ok:
                        st.session_state.pop("reset_email")
                    (st.success if ok else st.error)(message)
