from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

import auth
import core
import db
import theme

me = auth.current_user()
theme.hero(f"Welcome back, {me['name'].split()[0]}",
           "Everything happening in CareerCare at a glance: students, recommendations, feedback and progress.",
           pill="Admin dashboard")

stats = db.dashboard_stats(days=30)
sub = db.get_submission_stats()
roadmaps = db.student_roadmaps()
completed = sum(1 for r in roadmaps
                if r["done_items"] >= len(core.progress_items(r["data"]["planned"])) > 0)
avg_progress = (sum(r["done_items"] / max(1, len(core.progress_items(r["data"]["planned"]))) for r in roadmaps)
                / len(roadmaps)) if roadmaps else 0
rated = sub["thumbs_up"] + sub["thumbs_down"]


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


theme.cards([
    ("Waiting for counselors", str(sub["needs_review"]), "thumbs-down not yet reviewed"),
    ("Students", str(stats["users"].get("student", 0)),
     f"{plural(stats['users'].get('counselor', 0), 'counselor')} · {plural(stats['users'].get('admin', 0), 'admin')}"),
    ("Recommendations", str(stats["total"]), f"{stats['this_week']} in the last 7 days"),
], highlight_first=sub["needs_review"] > 0)
theme.cards([
    ("Student satisfaction", f"{sub['thumbs_up'] / rated:.0%}" if rated else "—",
     f"{sub['thumbs_up']} 👍 · {sub['thumbs_down']} 👎"),
    ("Roadmaps tracked", str(len(roadmaps)), f"average progress {avg_progress:.0%}"),
    ("Roadmaps completed", str(completed), "every skill and milestone ticked"),
], highlight_first=False)

with st.container(horizontal=True, gap="small"):
    st.page_link("app_pages/admin.py", label="Users & model", icon=":material/admin_panel_settings:")
    st.page_link("app_pages/model_performance.py", label="Model performance", icon=":material/insights:")

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("#### Recommendations per day (last 30 days)")
    days = pd.DataFrame({"day": pd.date_range(date.today() - timedelta(days=29), date.today())})
    counts = pd.DataFrame(stats["by_day"]) if stats["by_day"] else pd.DataFrame(columns=["day", "n"])
    counts["day"] = pd.to_datetime(counts["day"])
    daily = days.merge(counts, on="day", how="left").fillna({"n": 0})
    st.altair_chart(
        alt.Chart(daily).mark_bar(color=theme.GREEN_700, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("day:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, tickCount=6)),
            y=alt.Y("n:Q", title="Recommendations", axis=alt.Axis(tickMinStep=1)),
            tooltip=[alt.Tooltip("day:T", title="Day", format="%d %b %Y"), alt.Tooltip("n:Q", title="Recommendations")],
        ).properties(height=240),
        width="stretch",
    )
with right:
    st.markdown("#### Most chosen careers")
    if stats["top_careers"]:
        top = pd.DataFrame(stats["top_careers"])
        st.altair_chart(
            alt.Chart(top).mark_bar(color=theme.GREEN_700, cornerRadiusEnd=4, height=16).encode(
                y=alt.Y("role:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                x=alt.X("n:Q", title="Students", axis=alt.Axis(tickMinStep=1)),
                tooltip=[alt.Tooltip("role:N", title="Career"), alt.Tooltip("n:Q", title="Students")],
            ).properties(height=alt.Step(28)),
            width="stretch",
        )
    else:
        st.caption("No recommendations yet.")

st.markdown("#### Recent activity")
if stats["recent"]:
    recent = pd.DataFrame(stats["recent"])
    recent["rating"] = recent["rating"].map({1: "👍", 0: "👎"}).fillna("")
    st.dataframe(
        recent[["timestamp", "student", "career", "confidence", "rating"]],
        hide_index=True, width="stretch",
        column_config={
            "timestamp": st.column_config.DatetimeColumn("When", format="D MMM YYYY, h:mm a"),
            "student": "Student", "career": "Career chosen",
            "confidence": st.column_config.ProgressColumn("Model confidence", format="percent",
                                                          min_value=0, max_value=1),
            "rating": "Feedback",
        },
    )
else:
    st.info("No student activity yet. Recommendations appear here as students use the Career finder.",
            icon=":material/hourglass_empty:")
