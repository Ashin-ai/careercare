import json

import pandas as pd
import streamlit as st

import auth
import career_knowledge as ck
import db
import theme

theme.hero("Counselor review",
           "Review recommendations students flagged, correct them when you know better, and turn your "
           "corrections into training data. The model's original prediction is always kept for audit.",
           pill="Counselor")

me = auth.current_user()
stats = db.get_submission_stats()
theme.cards([
    ("Needs review", str(stats["needs_review"]), "thumbs-down not yet reviewed"),
    ("Recommendations", str(stats["total_submissions"]), "all time"),
    ("Student feedback", f"{stats['thumbs_up']} 👍 · {stats['thumbs_down']} 👎", "on chosen careers"),
    ("Corrected", str(stats["overridden"]), "become training examples"),
], highlight_first=stats["needs_review"] > 0)

submissions = db.get_all_submissions()
if not submissions:
    st.info("No student submissions yet.")
    st.stop()

queue = [s for s in submissions if s["feedback_rating"] == 0 and not s["feedback_reviewed"]]
review_tab, all_tab = st.tabs([f":material/flag: Review queue ({len(queue)})", ":material/table: All submissions"])

with all_tab:
    df = pd.DataFrame(submissions)
    df["feedback"] = df["feedback_rating"].map({1: "👍", 0: "👎"}).fillna("")
    df["student"] = df["student_name"].fillna("Guest")
    st.dataframe(
        df[["id", "timestamp", "student", "skills_input", "predicted_career", "confidence", "recommended_role",
            "chosen_role", "feedback", "admin_override", "reviewed_by"]],
        hide_index=True, width="stretch",
        column_config={
            "id": "ID", "timestamp": "Submitted", "student": "Student", "skills_input": "Skills",
            "predicted_career": "Model prediction",
            "confidence": st.column_config.ProgressColumn("Confidence", format="percent", min_value=0, max_value=1),
            "recommended_role": "Top match", "chosen_role": "Student chose", "feedback": "Feedback",
            "admin_override": "Correction", "reviewed_by": "Reviewed by",
        },
    )

with review_tab:
    if queue:
        st.caption("Students who gave a thumbs down to their recommendation, oldest first.")
        pool = list(reversed(queue))
    else:
        st.success("Nothing waiting for review. You can still pick any submission to correct.",
                   icon=":material/task_alt:")
        pool = submissions

    def _label(s):
        who = s["student_name"] or "Guest"
        flag = "👎 " if s["feedback_rating"] == 0 else ""
        return f"{flag}#{s['id']} · {who} · {s['chosen_role'] or s['recommended_role']} · {s['timestamp'][:16]}"

    selected_id = st.selectbox("Submission", [s["id"] for s in pool],
                               format_func=lambda i: _label(next(s for s in pool if s["id"] == i)))
    s = next(x for x in pool if x["id"] == selected_id)

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown(f"**Student:** {s['student_name'] or 'Guest'}"
                        + (f" ({s['student_email']})" if s["student_email"] else ""))
            st.markdown(f"**Skills:** {s['skills_input']}")
            st.markdown(f"**Model prediction:** {s['predicted_career']} ({s['confidence']:.0%})")
            st.markdown(f"**Top match:** {s['recommended_role']} · **Student chose:** {s['chosen_role'] or '—'}")
            if s["feedback_rating"] == 0:
                st.markdown(f"**Student's feedback:** 👎 {s['feedback_comment'] or '(no comment)'}"
                            + (f" — suggests **{s['suggested_career']}**" if s["suggested_career"] else ""))
            if s["admin_override"]:
                st.markdown(f"**Current correction:** {s['admin_override']} by {s['reviewed_by']} "
                            f"— _{s['override_note'] or ''}_")
        if s.get("profile_json"):
            p = json.loads(s["profile_json"])
            with st.expander("Full student profile"):
                st.write(f"**Education:** {p.get('education')} · {p.get('field')} · {p.get('experience')}")
                st.write("**Interests:** " + (", ".join(ck.INTERESTS.get(i, i) for i in p.get("interests", [])) or "—"))
                st.write("**Subjects:** " + (", ".join(p.get("chosen_subjects", p.get("subjects", []))) or "—"))
                st.write("**Work style (1-5):** " + ", ".join(
                    f"{ck.TRAITS[k][0]}: {v}" for k, v in p.get("traits", {}).items() if k in ck.TRAITS))
                st.write("**Priorities:** " + (", ".join(p.get("priorities", [])) or "—"))
                st.write(f"**Time:** {p.get('hours_per_week')} h/week, target {p.get('timeline')}")
                if p.get("goal"):
                    st.write(f"**Goal:** {p['goal']}")

    with right:
        with st.form(f"override_{selected_id}"):
            st.markdown("**Correct this recommendation**")
            default = s["admin_override"] or s["suggested_career"] or s["predicted_career"]
            new_career = st.selectbox("Correct career area", ck.CAREER_CLASSES,
                                      index=ck.CAREER_CLASSES.index(default) if default in ck.CAREER_CLASSES else 0)
            note = st.text_area("Note to the student (they'll see it, along with your name)",
                                value=s["override_note"] or "", height=90,
                                placeholder="e.g. Your interest in analysis and statistics fits Data Science better.")
            st.caption(f"Signed as **{me['name']}**. The student is notified of your review. Corrections are also "
                       f"used as training examples when an admin "
                       f"retrains the model.")
            c1, c2 = st.columns(2)
            save = c1.form_submit_button("Save correction", type="primary", icon=":material/save:")
            dismiss = c2.form_submit_button("Recommendation is fine", icon=":material/done:",
                                            disabled=s["feedback_rating"] != 0)
        if save:
            db.apply_override(selected_id, new_career, note.strip(), me["name"])
            st.toast("Correction saved", icon=":material/save:")
            st.rerun()
        if dismiss:
            db.mark_feedback_reviewed(selected_id, me["name"], note.strip() or None)
            st.toast("Marked as reviewed", icon=":material/done:")
            st.rerun()
