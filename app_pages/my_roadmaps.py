import streamlit as st

import auth
import core
import db
import resources
import student_ui
import theme
import visuals as viz

theme.hero("My roadmaps", "Tick off skills and milestones as you learn them and watch your progress grow.",
           pill="Your progress")

if auth.is_guest():
    st.info("Sign in to save roadmaps and track your progress. Guests' work isn't saved.",
            icon=":material/lock:")
    st.stop()

user = auth.current_user()
roadmaps = db.list_roadmaps(user["id"])
if not roadmaps:
    st.info("You haven't saved a roadmap yet. Open the Career finder, choose a career and click "
            "**Save to My roadmaps**.", icon=":material/bookmark:")
    if st.button("Go to the Career finder", icon=":material/search:", type="primary"):
        st.switch_page("app_pages/career_finder.py")
    st.stop()


def items_for(data):
    """Every tickable item (shared with the Career finder's "Learn & track", so ticks match)."""
    return core.progress_items(data["planned"])


def _toggle(roadmap_id, item_key, widget_key, role, planned):
    done = bool(st.session_state[widget_key])
    db.set_progress(roadmap_id, item_key, done)
    student_ui.record_tick(role, core.progress_items(planned), db.get_progress(roadmap_id), item_key, done)


labels = {}
for r in roadmaps:
    total = len(items_for(r["data"]))
    labels[r["id"]] = f"{r['role']} · {round(100 * r['done_items'] / total) if total else 0}% · saved {r['created'][:10]}"
wanted = st.session_state.pop("open_roadmap_id", None)  # arriving from the Career finder
ids = list(labels)
roadmap_id = st.selectbox("Roadmap", ids, format_func=labels.get,
                          index=ids.index(wanted) if wanted in ids else 0)
saved = next(r for r in roadmaps if r["id"] == roadmap_id)
data = saved["data"]
progress = db.get_progress(roadmap_id)
items = items_for(data)
done = sum(progress.get(key, False) for key, *_ in items)
pct = done / len(items) if items else 0

theme.cards([
    ("Career", data["chosen_role"], data["career"]),
    ("Progress", f"{pct:.0%}", f"{done} of {len(items)} items done"),
    ("Planned time", f"{data['planned'][-1]['end']:g} weeks", f"target: {data['target_weeks']} weeks"),
    ("Match score", f"{data['match']:.0%}", f"saved {saved['created'][:10]}"),
])
st.progress(pct, text=f"Overall progress: {pct:.0%}")
student_ui.celebrate(data["chosen_role"], data["planned"], items, progress)

with st.container(horizontal=True, vertical_alignment="center", gap="small"):
    student_ui.pdf_button(data, key=f"pdf_saved_{roadmap_id}")
    if st.button("Ask the AI mentor about this", icon=":material/forum:"):
        st.session_state.mentor_roadmap_id = roadmap_id
        st.switch_page("app_pages/ai_mentor.py")
    if st.button("Delete", icon=":material/delete:"):
        db.delete_roadmap(roadmap_id, user["id"])
        st.toast("Roadmap deleted", icon=":material/delete:")
        st.rerun()

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("#### Your checklist")
    for ph in data["planned"]:
        phase_items = [i for i in items if i[1] == ph["index"]]
        phase_done = sum(progress.get(key, False) for key, *_ in phase_items)
        icon = ":material/check_circle:" if phase_done == len(phase_items) else ":material/radio_button_unchecked:"
        with st.expander(f"{icon} Phase {ph['index']} · {ph['title']} — {phase_done}/{len(phase_items)} done",
                         expanded=0 < phase_done < len(phase_items) or (phase_done == 0 and ph["index"] == 1)):
            have = [s["name"] for s in ph["skills"] if s["have"]]
            if have:
                st.caption("Already had: " + ", ".join(have))
            for key, _, text, kind in phase_items:
                widget_key = f"prog_{roadmap_id}_{key}"
                label = f"**Milestone:** {text}" if kind == "milestone" else text
                st.checkbox(label, value=progress.get(key, False), key=widget_key,
                            on_change=_toggle, args=(roadmap_id, key, widget_key, data["chosen_role"],
                                                     data["planned"]))
                if kind == "skill":
                    links = " · ".join(f"[{r['title']}]({r['url']})" for r in resources.for_skill(text, limit=2))
                    st.caption(f":material/local_library: {links}")
with right:
    st.markdown("#### Timeline")
    st.altair_chart(viz.chart_gantt(data["planned"], data["target_weeks"], theme.GREEN_700), width="stretch")
    st.markdown("#### This week's plan")
    for item in data["roadmap"].get("weekly_plan", []):
        st.write(f"- {item}")
