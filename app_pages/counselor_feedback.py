import json
from datetime import datetime

import streamlit as st

import auth
import career_knowledge as ck
import db
import student_ui
import theme

theme.hero("Counselor feedback",
           "When a counselor reviews one of your recommendations, their advice appears here.",
           pill="Your reviews")

if auth.is_guest():
    st.info("Sign in to receive counselor feedback. Guests' recommendations can be reviewed, but the answer "
            "can only reach you while you're still on the Career finder.", icon=":material/lock:")
    st.stop()

user = auth.current_user()
reviews = db.student_reviews(user["id"])
if not reviews:
    st.info("No reviews yet. If a recommendation doesn't feel right, give it a 👎 on the Career finder and "
            "tell us why; a counselor will review it and reply here.", icon=":material/rate_review:")
    st.stop()

# Opening this page counts as reading the reviews: mark them read, then rerun once so the
# "(n new)" count in the menu clears, keeping the "New" badges for this visit.
unread = {r["id"] for r in reviews if not r["review_seen"]}
if unread:
    st.session_state.review_new_ids = unread
    db.mark_reviews_seen(user["id"])
    st.rerun()
new_ids = st.session_state.pop("review_new_ids", set())


def _open(review, role):
    student_ui.open_reviewed_career(review, role)
    st.session_state._go_finder = True


def _when(ts):
    try:
        return datetime.fromisoformat(ts).strftime("%d %b %Y, %I:%M %p")
    except (TypeError, ValueError):
        return ts or ""


for review in reviews:
    is_new = review["id"] in new_ids
    original = review["chosen_role"] or review["recommended_role"]
    who = review["reviewed_by"] or "A counselor"
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            if is_new:
                st.badge("New", icon=":material/fiber_new:", color="orange")
            if review["review_status"] == "corrected":
                st.badge(f"Corrected to {review['admin_override']}", icon=":material/edit_note:", color="green")
            else:
                st.badge("Confirmed", icon=":material/verified:", color="green")
            st.caption(f"Reviewed by **{who}** · {_when(review['reviewed_at'])}")

        st.markdown(f"**Your recommendation:** {original}  ·  *made {_when(review['timestamp'])}*")
        if review.get("override_note"):
            st.markdown(f"> {review['override_note']}")

        if review["review_status"] == "confirmed":
            st.write(f"{who} checked your profile and agrees **{original}** is a good fit. Keep going!")
            if review["profile_json"]:
                st.button(f"Open {original}", key=f"open_{review['id']}", icon=":material/map:",
                          on_click=_open, args=(review, original))
        elif review["profile_json"]:
            area = review["admin_override"]
            res = student_ui.compute_result(json.loads(review["profile_json"]), review["id"])
            options = student_ui.roles_in_area(res["results"], area)
            st.write(f"Careers in **{area}** that fit your profile best:")
            cols = st.columns(len(options) or 1)
            for col, r in zip(cols, options):
                with col.container(border=True):
                    st.markdown(f"**{r['role']}**")
                    st.progress(min(1.0, r["score"]), text=f"{r['score']:.0%} match")
                    st.caption(ck.ROLES_BY_NAME[r["role"]]["summary"])
                    st.button("Choose this career", key=f"pick_{review['id']}_{r['role']}",
                              icon=":material/arrow_forward:", width="stretch",
                              on_click=_open, args=(review, r["role"]))

# after a "Choose" / "Open" click, go straight to the roadmap
if st.session_state.get("result") and st.session_state.pop("_go_finder", False):
    st.switch_page("app_pages/career_finder.py")
