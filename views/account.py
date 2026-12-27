import streamlit as st

from accounts import auth

user = st.session_state["user"]

st.title("My account")
info = auth.get_user_info(user["id"])
st.write(f"**Username:** {info['username']}")
st.write(f"**Email:** {info['email'] or '-'}")
st.write(f"**Role:** {info['role']}")
st.write(f"**Account created:** {info['created_at']} (UTC)")
st.write(f"**Last login:** {info['last_login'] or '-'} (UTC)")

st.subheader("Change email")
with st.form("email_form", clear_on_submit=True):
    new_email = st.text_input("New email address")
    email_pw = st.text_input("Your password", type="password", key="email_pw")
    change_email = st.form_submit_button("Change email")
if change_email:
    ok, message = auth.update_email(user["id"], email_pw, new_email)
    (st.success if ok else st.error)(message)

st.subheader("Change password")
with st.form("pw_form", clear_on_submit=True):
    old = st.text_input("Current password", type="password")
    new1 = st.text_input("New password", type="password", help=f"At least {auth.MIN_PASSWORD} characters.")
    new2 = st.text_input("Repeat the new password", type="password")
    change = st.form_submit_button("Change password")
if change:
    if new1 != new2:
        st.error("The two new passwords are not the same.")
    else:
        ok, message = auth.change_password(user["id"], old, new1)
        (st.success if ok else st.error)(message)

st.subheader("Delete account")
with st.form("delete_form", clear_on_submit=True):
    st.caption("This removes your account and saved settings. It cannot be undone.")
    confirm = st.checkbox("I understand")
    pw = st.text_input("Password", type="password", key="delete_pw")
    delete = st.form_submit_button("Delete my account")
if delete:
    if not confirm:
        st.error("Tick the box first.")
    else:
        ok, message = auth.delete_user(user["id"], pw)
        if ok:
            st.session_state.clear()
            st.rerun()
        else:
            st.error(message)
