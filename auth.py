"""
Sign-in, sign-up and guest access.

Roles
  student    career finder, saved roadmaps, AI mentor
  counselor  + review queue (feedback, overrides)
  admin      + user management, model retraining

The first admin is created on first launch. For a deployed app, set
ADMIN_EMAIL and ADMIN_PASSWORD (env or secrets) instead: the account is then
created automatically and the public "create admin" form never appears.
Nothing here stores a password in code.
"""

import streamlit as st

import core
import db
import theme

GUEST = {"id": None, "name": "Guest", "email": None, "role": "student", "guest": True}


def current_user():
    return st.session_state.get("user")


def is_guest():
    user = current_user()
    return bool(user and user.get("guest"))


def has_role(*roles):
    user = current_user()
    return bool(user) and user["role"] in roles


def sign_in(user):
    # Starting a new session: forget anything from a previous user
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.user = user


def sign_out():
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def bootstrap_admin():
    """Create the admin from ADMIN_EMAIL / ADMIN_PASSWORD if configured and no admin exists yet."""
    email, password = core.setting("ADMIN_EMAIL"), core.setting("ADMIN_PASSWORD")
    if email and password and db.count_users("admin") == 0:
        try:
            db.create_user(email, "Administrator", password, role="admin")
        except ValueError:
            pass  # e.g. the email already belongs to a student; handled on the admin setup screen


def _first_admin_form():
    st.info("Welcome! No administrator exists yet. Create the admin account to finish setting up. "
            "Admins manage users and retrain the model; students sign up themselves.",
            icon=":material/admin_panel_settings:")
    with st.form("first_admin"):
        name = st.text_input("Your name")
        email = st.text_input("Email")
        password = st.text_input("Password (8+ characters)", type="password")
        confirm = st.text_input("Confirm password", type="password")
        if st.form_submit_button("Create admin account", type="primary", icon=":material/shield_person:"):
            if password != confirm:
                st.error("Passwords don't match.")
            else:
                try:
                    user = db.create_user(email, name, password, role="admin")
                    sign_in(user)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))


def login_page():
    theme.hero(
        "Find the career that fits you",
        "Sign in to save your roadmaps, track your progress and chat with your AI career mentor. "
        "Or continue as a guest to try it out.",
        pill="AI career guidance",
    )
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        if db.count_users("admin") == 0:
            _first_admin_form()
            st.divider()

        sign_in_tab, sign_up_tab = st.tabs(["Sign in", "Create a student account"])
        with sign_in_tab:
            with st.form("sign_in"):
                email = st.text_input("Email")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in", type="primary", icon=":material/login:", width="stretch"):
                    user = db.authenticate(email, password)
                    if user:
                        sign_in(user)
                        st.rerun()
                    else:
                        st.error("That email and password don't match.")
        with sign_up_tab:
            with st.form("sign_up"):
                name = st.text_input("Your name")
                email = st.text_input("Email", key="signup_email")
                password = st.text_input("Password (8+ characters)", type="password", key="signup_pw")
                confirm = st.text_input("Confirm password", type="password")
                if st.form_submit_button("Create account", type="primary", icon=":material/person_add:",
                                         width="stretch"):
                    if password != confirm:
                        st.error("Passwords don't match.")
                    else:
                        try:
                            sign_in(db.create_user(email, name, password, role="student"))
                            st.rerun()
                        except ValueError as e:
                            st.error(str(e))

        st.write("")
        if st.button("Continue as guest", icon=":material/visibility:", width="stretch"):
            sign_in(dict(GUEST))
            st.rerun()
        st.caption("Guests can get recommendations, roadmaps, the PDF report and the AI mentor, "
                   "but nothing is saved after you leave.")
