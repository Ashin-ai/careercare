"""
AI-Based Career Recommendation System — Streamlit app entry point
Run with:  streamlit run app.py

Pages (each role sees only what it needs):
  Student    Career finder · My roadmaps · AI mentor · Model performance
  Counselor  Review queue · Model performance
  Admin      Dashboard · Users & model (users, retraining) · Model performance

Settings (environment variables or .streamlit/secrets.toml), all optional:
  ANTHROPIC_API_KEY           live AI mentor (and live roadmaps with USE_LIVE_GENAI=1)
  USE_LIVE_GENAI=1            generate roadmaps with the LLM instead of the offline catalog
  CLAUDE_MODEL                model for the AI mentor (default claude-opus-5)
  ADMIN_EMAIL, ADMIN_PASSWORD create the first admin automatically (otherwise
                              the app asks on first launch)
  CAREER_DB_PATH              database file (default submissions.db)
"""

import streamlit as st

import auth
import db
import theme

st.set_page_config(page_title="CareerCare · AI career recommendations", page_icon="🎯", layout="wide")
theme.apply()
db.init_db()
auth.bootstrap_admin()

user = auth.current_user()
if user and not user.get("guest"):
    fresh = db.get_user(user["id"])     # the account may have been deleted or its role changed by an admin
    if fresh is None:
        auth.sign_out()
        st.session_state.signed_out_msg = "Your account was removed by an administrator."
        user = None
    elif fresh["role"] != user["role"] or fresh["name"] != user["name"]:
        user.update(fresh)
if not user:
    msg = st.session_state.pop("signed_out_msg", None)
    if msg:
        st.warning(msg, icon=":material/person_off:")
    auth.login_page()
    st.stop()

# ---- sidebar: brand + who's signed in ----
theme.sidebar_brand()
with st.sidebar:
    with st.container(border=True):
        st.markdown(f"**{user['name']}**")
        st.caption(user["email"] or "Not signed in: nothing is saved")
        st.badge(user["role"].title() if not user.get("guest") else "Guest",
                 icon=":material/verified_user:", color="green")
        label = "Sign in / sign up" if user.get("guest") else "Sign out"
        if st.button(label, icon=":material/logout:", width="stretch"):
            auth.sign_out()
            st.rerun()

# ---- navigation: each role sees only what it needs ----
def page(path, title, icon, default=False):
    return st.Page(path, title=title, icon=icon, default=default)


performance = page("app_pages/model_performance.py", "Model performance", ":material/insights:")

if auth.has_role("admin"):
    pages = {
        "Admin": [
            page("app_pages/admin_dashboard.py", "Dashboard", ":material/space_dashboard:", default=True),
            page("app_pages/admin.py", "Users & model", ":material/admin_panel_settings:"),
            performance,
        ],
    }
elif auth.has_role("counselor"):
    pages = {
        "Counselor": [
            page("app_pages/counselor.py", "Review queue", ":material/rate_review:", default=True),
            performance,
        ],
    }
else:  # students and guests
    new_reviews = 0 if user.get("guest") else db.unseen_review_count(user["id"])
    pages = {
        "Student": [
            page("app_pages/career_finder.py", "Career finder", ":material/explore:", default=True),
            page("app_pages/my_roadmaps.py", "My roadmaps", ":material/bookmarks:"),
            page("app_pages/ai_mentor.py", "AI mentor", ":material/forum:"),
            page("app_pages/counselor_feedback.py",
                 f"Counselor feedback ({new_reviews} new)" if new_reviews else "Counselor feedback",
                 ":material/mark_chat_unread:" if new_reviews else ":material/rate_review:"),
        ],
        "Insights": [performance],
    }

st.navigation(pages).run()
