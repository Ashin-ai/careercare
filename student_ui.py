"""
Student-facing UI: the profile form, the recommendation pipeline, career
choice, and the result tabs. Used by app_pages/career_finder.py.

After a recommendation, the student picks one of the top careers (or any of
the 20). Everything below (summary, roadmap, projects & interview prep, the
PDF report, saving and the AI mentor) follows that chosen career.
"""

import html
import json
import random
import time
from datetime import date

import pandas as pd
import streamlit as st

import auth
import background_detect
import career_knowledge as ck
import core
import db
import recommender as rec
import resources
import theme
import visuals as viz
from pdf_report import build_report

STEP_DELAY = 0.35   # seconds between the animated "preparing" steps
N_CHOICES = 5       # career options shown as cards

try:  # resume upload is optional: provided by resume_parser.py when present
    import resume_parser
except ImportError:
    resume_parser = None


# =================================================================
# Profile form (+ optional resume upload that pre-fills it)
# =================================================================
def _apply_resume():
    """on_change callback: parse the uploaded resume and pre-fill the form widgets."""
    upload = st.session_state.get("resume_upload")
    if not upload or resume_parser is None:
        return
    try:
        model, vectorizer, _ = core.load_artifacts()
        found = resume_parser.extract_skills(upload, vectorizer=vectorizer)
    except resume_parser.ResumeError as e:
        st.session_state.resume_msg = ("error", str(e))
        return
    listed = [s for s in found.get("listed", []) if s in ck.ALL_SKILLS]
    st.session_state.pf_skills = list(dict.fromkeys(st.session_state.get("pf_skills", []) + listed))
    other = [s for s in found.get("other", []) if s]
    if other:
        existing = rec.split_skills(st.session_state.get("pf_other", ""))
        st.session_state.pf_other = ", ".join(dict.fromkeys(existing + other))
    interests = [i for i in found.get("interests", []) if i in ck.INTERESTS]
    if interests:
        st.session_state.pf_interests = list(dict.fromkeys((st.session_state.get("pf_interests") or []) + interests))

    # Education level (incl. whether the highest degree is still in progress), field and experience
    try:
        background = background_detect.detect_background(resume_parser.extract_text(upload.name, upload.getvalue()))
    except Exception:
        background = {}
    detected = []
    for key, value, options in (("pf_education", background.get("education"), ck.EDUCATION_LEVELS),
                                ("pf_field", background.get("field"), list(ck.FIELDS_OF_STUDY)),
                                ("pf_experience", background.get("experience"), list(ck.EXPERIENCE_LEVELS))):
        if value in options:
            st.session_state[key] = value
            detected.append(value)

    msg = (f"Added {len(listed) + len(other)} skills"
           f"{f' and {len(interests)} interests' if interests else ''} from your resume.")
    if detected:
        msg += " Detected your background: **" + " · ".join(detected) + "**."
    st.session_state.resume_msg = ("ok", msg + " Check everything below and adjust anything that's off.")


def resume_box():
    if resume_parser is None:
        return
    with st.container(border=True):
        c1, c2 = st.columns([2, 3], vertical_alignment="center")
        c1.markdown("**:material/upload_file: Have a resume?** Upload it and we'll fill in your skills.")
        c2.file_uploader("Resume (PDF, Word or text)", type=getattr(resume_parser, "SUPPORTED_TYPES", ["pdf", "docx"]),
                         key="resume_upload",
                         on_change=_apply_resume, label_visibility="collapsed")
        msg = st.session_state.pop("resume_msg", None)
        if msg:
            (st.success if msg[0] == "ok" else st.error)(msg[1])


def profile_form():
    # Defaults live in session state so a resume upload can pre-fill these widgets
    st.session_state.setdefault("pf_education", ck.DEFAULT_EDUCATION)
    st.session_state.setdefault("pf_field", list(ck.FIELDS_OF_STUDY)[0])
    st.session_state.setdefault("pf_experience", list(ck.EXPERIENCE_LEVELS)[1])
    with st.form("profile_form"):
        theme.section(1, "About you", "Your background helps size the roadmap")
        c1, c2, c3 = st.columns(3)
        education = c1.selectbox("Education level", ck.EDUCATION_LEVELS, key="pf_education",
                                 help="Pick “(in progress)” if you're still studying for that degree.")
        field = c2.selectbox("Field of study", list(ck.FIELDS_OF_STUDY), key="pf_field")
        experience = c3.selectbox("Experience so far", list(ck.EXPERIENCE_LEVELS), key="pf_experience",
                                  help="Used to size your roadmap: beginners get more time per phase.")

        theme.section(2, "Your skills", "Skills from the list count the most for the ML model")
        picked = st.multiselect(
            "Skills you already have", ck.ALL_SKILLS, key="pf_skills",
            placeholder="Start typing, e.g. Python, Web Development, Statistics",
            help="These names match what the ML model was trained on, so they count the most.",
        )
        other = st.text_input("Other skills not in the list (comma-separated)", key="pf_other",
                              placeholder="e.g. Figma, Kotlin, Excel, Arduino")

        theme.section(3, "Interests & favourite subjects", "These narrow a career area down to a specific role")
        interests = st.pills("What do you enjoy doing?", list(ck.INTERESTS), format_func=ck.INTERESTS.get,
                             selection_mode="multi", key="pf_interests")
        subjects = st.pills("Favourite subjects", ck.SUBJECTS, selection_mode="multi")

        theme.section(4, "How you like to work", "1 = not at all · 5 = very much")
        cols = st.columns(len(ck.TRAITS))
        traits = {}
        for col, (key, (label, low, high)) in zip(cols, ck.TRAITS.items()):
            traits[key] = col.slider(label, 1, 5, 3, help=f"1 = {low} · 5 = {high}")
        priorities = st.pills("What matters most to you in a career? (up to 3)", ck.PRIORITIES,
                              selection_mode="multi")

        theme.section(5, "Goals & time", "Used to plan your timeline and weekly schedule")
        c1, c2 = st.columns(2)
        hours = c1.slider("Hours per week you can spend learning", 2, 40, 10)
        timeline = c2.select_slider("I want to be job-ready in", list(ck.TIMELINES), value="6 months")
        goal = st.text_input("Dream role, company or goal (optional)",
                             placeholder="e.g. Work on self-driving cars / get an internship at a startup")

        submitted = st.form_submit_button("Get my career recommendation", type="primary",
                                          icon=":material/auto_awesome:")

    skills = list(dict.fromkeys(picked + rec.split_skills(other)))
    implied = ck.FIELDS_OF_STUDY.get(field, [])
    profile = {
        "education": education, "field": field, "experience": experience,
        "skills": skills, "interests": interests or [],
        "subjects": list(dict.fromkeys((subjects or []) + implied)),
        "chosen_subjects": subjects or [],
        "traits": traits, "priorities": (priorities or [])[:3],
        "hours_per_week": hours, "timeline": timeline, "goal": goal.strip(),
    }
    return submitted, profile


# =================================================================
# Pipeline
# =================================================================
def run_recommendation(profile):
    """Runs the full pipeline while showing each step as it happens."""
    model, vectorizer, label_encoder = core.load_artifacts()
    classes = list(label_encoder.classes_)
    user = auth.current_user() or {}

    with st.status("Preparing your career recommendation…", expanded=True) as status:
        def step(msg):
            st.write(msg)
            time.sleep(STEP_DELAY)

        step(f":material/person: Reading your profile: {len(profile['skills'])} skills, "
             f"{len(profile['interests'])} interests, {len(profile['subjects'])} subjects")

        model_text, matches = rec.match_skills(profile["skills"], vectorizer)
        n_exact = sum(m["how"] == "exact" for m in matches)
        n_fuzzy = sum(m["how"] == "fuzzy" for m in matches)
        n_none = sum(m["how"] == "none" for m in matches)
        step(f":material/cleaning_services: Cleaned and matched your skills: **{n_exact + n_fuzzy}** recognised "
             f"by the model ({n_fuzzy} typo-corrected), {n_none} used for role matching only")

        X, probs = rec.predict(model_text, model, vectorizer)
        explanation = None
        if probs is not None:
            explanation = rec.explain(X, model_text, model, vectorizer, label_encoder)
            step(f":material/calculate: TF-IDF turned them into a vector of {explanation['n_features']} numbers "
                 f"({X.nnz} non-zero)")
            top_i = explanation["top_index"]
            step(f":material/forest: Random Forest: {explanation['vote_counts'][top_i]} of 200 decision trees "
                 f"voted for **{classes[top_i]}** ({explanation['probs'][top_i]:.0%} probability)")
        else:
            step(":material/warning: None of your skills are in the model's vocabulary, so the prediction relies "
                 "on profile fit only")

        results, ml_weight = rec.score_roles(profile, probs, classes)
        step(f":material/target: Scored {len(ck.ROLES)} specific roles against your interests, subjects, "
             f"work style and priorities")

        top = results[0]
        profile_json = json.dumps(profile, sort_keys=True)
        step(f":material/map: Preparing roadmaps for your top {N_CHOICES} careers…")
        for r in results[:N_CHOICES]:  # warm the cache so switching careers is instant
            core.build_plan(profile, profile_json, r["role"])
        status.update(label=f"Done! Your best match is {top['role']}. Pick the career you want below.",
                      state="complete", expanded=False)

    # Log the submission so counselors can review it later (admin previews are marked as tests)
    preview = auth.has_role("admin")
    if probs is not None:
        ml_top = explanation["top_index"]
        order = sorted(range(len(classes)), key=lambda i: -probs[i])
        sid = db.log_submission(", ".join(profile["skills"]), classes[ml_top], probs[ml_top],
                                [classes[i] for i in order[1:3]], top["role"], profile, user.get("id"),
                                preview=preview)
    else:
        sid = db.log_submission(", ".join(profile["skills"]) or "(none)", top["career"], 0.0,
                                [r["role"] for r in results[1:3]], top["role"], profile, user.get("id"),
                                preview=preview)

    st.session_state.chosen_role = None  # the student picks the career themselves
    for k in [k for k in st.session_state if str(k).startswith("mentor_messages::current")]:
        del st.session_state[k]  # new recommendation, fresh mentor chat
    return {
        "submission_id": sid, "profile": profile, "profile_json": profile_json, "model_text": model_text,
        "matches": matches, "explanation": explanation, "results": results,
        "ml_weight": ml_weight, "classes": classes,
    }


def compute_result(profile, submission_id):
    """Same pipeline as run_recommendation, quietly and without logging a new submission
    (used to reopen a past recommendation, e.g. after a counselor review)."""
    model, vectorizer, label_encoder = core.load_artifacts()
    classes = list(label_encoder.classes_)
    model_text, matches = rec.match_skills(profile["skills"], vectorizer)
    X, probs = rec.predict(model_text, model, vectorizer)
    explanation = rec.explain(X, model_text, model, vectorizer, label_encoder) if probs is not None else None
    results, ml_weight = rec.score_roles(profile, probs, classes)
    return {
        "submission_id": submission_id, "profile": profile, "profile_json": json.dumps(profile, sort_keys=True),
        "model_text": model_text, "matches": matches, "explanation": explanation, "results": results,
        "ml_weight": ml_weight, "classes": classes,
    }


def roles_in_area(results, career, n=3):
    """Best-matching specific roles inside a career area (results are already sorted by score)."""
    return [r for r in results if r["career"] == career][:n]


def open_reviewed_career(review, role):
    """Load a reviewed recommendation with the chosen role into the Career finder."""
    profile = json.loads(review["profile_json"])
    st.session_state.result = compute_result(profile, review["id"])
    st.session_state.chosen_role = role
    db.set_chosen_role(review["id"], role)


def _apply_correction(res, role):
    st.session_state.chosen_role = role
    db.set_chosen_role(res["submission_id"], role)


def render_review_banner(res):
    """If a counselor has reviewed the recommendation on screen, show what they said."""
    review = db.get_review(res["submission_id"])
    if not review:
        return
    who = review["reviewed_by"] or "A counselor"
    note = f" Their note: “{review['override_note']}”" if review.get("override_note") else ""
    if review["review_status"] == "confirmed":
        st.success(f"**{who} reviewed this recommendation and confirmed it fits you.**{note}",
                   icon=":material/verified:")
        return
    area = review["admin_override"]
    with st.container(border=True):
        st.markdown(f":material/rate_review: **{who} reviewed your recommendation** and suggests the "
                    f"**{area}** career area instead.{note}")
        options = roles_in_area(res["results"], area)
        if options:
            with st.container(horizontal=True, gap="small"):
                for r in options:
                    st.button(f"Choose {r['role']} ({r['score']:.0%})", key=f"review_pick_{r['role']}",
                              on_click=_apply_correction, args=(res, r["role"]),
                              type="primary" if r is options[0] else "secondary")


def chosen_data(res, role=None):
    """Everything about the chosen career in plain data: used by the tabs, PDF, saving and the AI mentor."""
    role = role or st.session_state.get("chosen_role")
    if not role:
        raise ValueError("No career chosen yet")
    result = next(r for r in res["results"] if r["role"] == role)
    plan = core.build_plan(res["profile"], res["profile_json"], role)
    user = auth.current_user() or {}
    return {
        "student": None if user.get("guest") else user.get("name"),
        "generated": date.today().strftime("%d %b %Y"),
        "submission_id": res["submission_id"],
        "profile": res["profile"],
        "results": [{"role": r["role"], "career": r["career"], "score": r["score"]} for r in res["results"][:N_CHOICES]],
        "chosen_role": role, "career": result["career"], "match": result["score"],
        "summary": ck.ROLES_BY_NAME[role]["summary"],
        "reasons": core.why_it_fits(result, res["profile"], res["explanation"] is not None),
        "planned": plan["planned"], "roadmap": plan["roadmap"], "target_weeks": plan["target_weeks"],
        "genai_error": plan["error"],
    }


# =================================================================
# Choosing a career
# =================================================================
def _choose(role, submission_id):
    st.session_state.chosen_role = role
    db.set_chosen_role(submission_id, role)


def _choose_from_list(submission_id):
    role = st.session_state.get("explore_role")
    if role:
        _choose(role, submission_id)
        st.session_state.explore_role = None


def render_choice(res):
    chosen = st.session_state.get("chosen_role")
    sid = res["submission_id"]
    st.subheader(":material/touch_app: Choose your career")
    st.caption("These are your best matches. Pick the one you want to pursue: your roadmap, projects, "
               "interview prep, PDF report and AI mentor will all be built for it.")

    with st.container(horizontal=True, gap="small"):
        for rank, r in enumerate(res["results"][:N_CHOICES], 1):
            info = ck.ROLES_BY_NAME[r["role"]]
            is_chosen = r["role"] == chosen
            with st.container(border=True, width=250):
                st.caption(f"#{rank} · {ck.CLASS_SHORT.get(r['career'], r['career'])}")
                st.markdown(f"**{r['role']}**")
                st.progress(min(1.0, r["score"]), text=f"{r['score']:.0%} match")
                st.caption(info["summary"])
                if is_chosen:
                    st.button("Selected", key=f"pick_{r['role']}", icon=":material/check_circle:",
                              type="primary", disabled=True, width="stretch")
                else:
                    st.button("Choose this career", key=f"pick_{r['role']}", width="stretch",
                              on_click=_choose, args=(r["role"], sid))

    others = [r["role"] for r in res["results"][N_CHOICES:]]
    st.selectbox("Or explore any other career", others, index=None, key="explore_role",
                 placeholder=f"Browse the other {len(others)} careers (sorted by match)",
                 format_func=lambda role: f"{role} — {next(x['score'] for x in res['results'] if x['role'] == role):.0%} match",
                 on_change=_choose_from_list, args=(sid,))


# =================================================================
# Actions: save, PDF, mentor, feedback
# =================================================================
@st.cache_data(show_spinner=False, max_entries=50)
def pdf_bytes(cache_key, _data):
    return build_report(
        profile=_data["profile"], results=_data["results"], chosen_role=_data["chosen_role"],
        planned=_data["planned"], roadmap=_data["roadmap"], reasons=_data["reasons"],
        student_name=_data["student"],
    )


def pdf_button(data, key):
    cache_key = (data.get("submission_id"), data["chosen_role"], data["generated"], key)
    st.download_button(
        "Download PDF report", data=pdf_bytes(cache_key, data),
        file_name=f"career-report-{data['chosen_role'].split(' (')[0].replace(' / ', '-').replace(' ', '-').lower()}.pdf",
        mime="application/pdf", icon=":material/picture_as_pdf:", key=key, on_click="ignore",
    )


def _save(data):
    user = auth.current_user()
    db.save_roadmap(user["id"], data["submission_id"], data["chosen_role"], data["career"], data)
    st.toast(f"Saved “{data['chosen_role']}” to My roadmaps. Mark skills as learned there.",
             icon=":material/bookmark_added:")


def _feedback_changed(sid, role, career, key):
    rating = st.session_state.get(key)
    if rating is None:
        return
    user = auth.current_user() or {}
    db.save_feedback(sid, user.get("id"), role, career, rating)
    if rating == 1:
        st.toast("Thanks! Your feedback helps improve future recommendations.", icon=":material/thumb_up:")


def render_actions(data):
    guest = auth.is_guest()
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.button("Save to My roadmaps", icon=":material/bookmark_add:", on_click=_save, args=(data,),
                  disabled=guest, help="Sign in to save roadmaps and track progress" if guest else None)
        pdf_button(data, key="pdf_finder")
        if st.button("Ask the AI mentor", icon=":material/forum:"):
            st.switch_page("app_pages/ai_mentor.py")

    sid, role = data["submission_id"], data["chosen_role"]
    existing = db.get_feedback(sid, role)
    key = f"fb_{sid}_{role}"
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.caption(f"Is **{role}** a good recommendation for you?")
        st.feedback("thumbs", key=key, default=existing["rating"] if existing else None,
                    on_change=_feedback_changed, args=(sid, role, data["career"], key))

    rating = st.session_state.get(key, existing["rating"] if existing else None)
    if rating == 0:
        with st.form(f"fb_detail_{sid}_{role}", border=True):
            st.markdown("Sorry about that. Tell us what would fit you better; a counselor will review it.")
            c1, c2 = st.columns([1, 2])
            suggested = c1.selectbox("Career area that fits you better", ck.CAREER_CLASSES, index=None,
                                     placeholder="Optional")
            comment = c2.text_input("What's off about this recommendation?",
                                    value=(existing or {}).get("comment") or "")
            if st.form_submit_button("Send to a counselor", icon=":material/send:"):
                user = auth.current_user() or {}
                db.save_feedback(sid, user.get("id"), role, data["career"], 0, suggested, comment.strip() or None)
                st.success("Sent. A counselor will review your recommendation.")


# =================================================================
# Result tabs
# =================================================================
def render_results(res):
    render_review_banner(res)
    render_choice(res)
    st.divider()

    if not st.session_state.get("chosen_role"):
        st.info("**Choose a career above** to see its roadmap, study materials, projects, interview prep, "
                "PDF report and AI mentor.", icon=":material/touch_app:")
        return

    data = chosen_data(res)
    exp = res["explanation"]

    if exp is not None:
        ml_class = res["classes"][exp["top_index"]]
        area = ("ML-predicted career area", ck.CLASS_SHORT.get(ml_class, ml_class),
                f"{exp['probs'][exp['top_index']]:.0%} model confidence")
    else:
        area = ("ML-predicted career area", "—", "no skills the model knows")
    theme.cards([
        ("Your chosen career", data["chosen_role"], data["career"]),
        ("Match score", f"{data['match']:.0%}", "ML prediction + profile fit"),
        area,
    ])
    if data["genai_error"]:
        st.warning(f"GenAI call failed ({data['genai_error']}); showing the offline roadmap instead.")
    render_actions(data)

    t1, t2, t3, t4 = st.tabs([":material/map: Roadmap", ":material/work: Projects & interview prep",
                              ":material/leaderboard: Why these careers", ":material/psychology: How the AI decided"])
    with t1:
        render_roadmap(data)
    with t2:
        render_prep(data)
    with t3:
        render_matches(res, data)
    with t4:
        render_algorithm(res)


def render_matches(res, data):
    results, profile = res["results"], res["profile"]
    role = data["chosen_role"]
    role_info = ck.ROLES_BY_NAME[role]

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"### {role}")
        st.caption(f"Career area: {data['career']} · {data['match']:.0%} match")
        st.write(role_info["summary"])
        if data["reasons"]:
            st.markdown("**Why this fits you:** " + "; ".join(data["reasons"]) + ".")
        st.markdown("#### How each role scored")
        st.altair_chart(viz.chart_role_breakdown(results), width="stretch")
        st.caption("Each bar adds up the points a role earned from the ML prediction and from each part of "
                   "your profile. Hover a segment for details.")
    with right:
        st.markdown("#### You vs. the role's typical work style")
        st.altair_chart(viz.chart_traits(profile["traits"], role_info["traits"], role), width="stretch")

    with st.expander("See all 20 role scores as a table"):
        table = pd.DataFrame([{
            "Role": r["role"], "Career area": r["career"], "Match": round(r["score"] * 100),
            "ML probability (area)": f"{r['ml_prob']:.0%}",
            **{viz.FIT_LABELS[k]: f"{v:.0%}" for k, v in r["raw_parts"].items()},
        } for r in results])
        st.dataframe(table, hide_index=True, width="stretch")


# =================================================================
# Celebrations: phase complete (toast) and roadmap complete (balloons + banner)
# =================================================================
ROADMAP_DONE = [
    "You did it, {name}! Every skill and milestone on your {role} roadmap is complete. "
    "That took real consistency. Be proud of how far you've come.",
    "Roadmap complete, {name}! You started with the basics and finished job-ready as a {role}. "
    "The hardest part, showing up week after week, is already behind you.",
    "Huge milestone, {name}! You've finished the entire {role} roadmap. "
    "Your future team is lucky to have someone this determined.",
    "Congratulations, {name}! From first lesson to final milestone, you've completed the {role} roadmap. "
    "This is what turning a goal into reality looks like.",
]
PHASE_DONE = [
    "Phase {i} complete: {title}! Keep the momentum going.",
    "Nice work! You finished Phase {i}: {title}. {left} to go.",
    "Phase {i} done! Every phase brings you closer to becoming a {role}.",
    "Great progress! {title} is complete. {left} left on your journey.",
]
NEXT_STEPS = [
    "Update your resume and LinkedIn with the skills you just learned",
    "Polish 2–3 portfolio projects and put them on GitHub",
    "Practise the interview questions in **Projects & interview prep**",
    "Ask the **AI mentor** for a mock interview",
    "Apply to 5–10 roles or internships every week",
]
CONFETTI_COLORS = ["#9CC5A9", "#D9A93E", "#FBF7EE", "#eb6834", "#1baf7a", "#e87ba4"]


def record_tick(role, items, progress, item_key, done):
    """After a tick, remember whether it just completed a phase or the whole roadmap (shown on the next run)."""
    if not done:
        return
    phase = next((i for key, i, *_ in items if key == item_key), None)
    if items and all(progress.get(key) for key, *_ in items):
        st.session_state.celebrate = {"role": role, "kind": "roadmap"}
    elif phase is not None and all(progress.get(key) for key, i, *_ in items if i == phase):
        st.session_state.celebrate = {"role": role, "kind": "phase", "phase": phase}


def celebrate(role, planned, items, progress):
    """Show the pending celebration for this career (once), and the 'complete' banner while it's finished."""
    pending = st.session_state.get("celebrate")
    animate = False
    if pending and pending["role"] == role:
        st.session_state.pop("celebrate")
        if pending["kind"] == "roadmap":
            st.balloons()
            animate = True
        else:
            ph = next(p for p in planned if p["index"] == pending["phase"])
            left_n = sum(1 for p in planned
                         if not all(progress.get(k) for k, i, *_ in items if i == p["index"]))
            left = f"{left_n} phase{'s' if left_n != 1 else ''}"
            st.toast(random.choice(PHASE_DONE).format(i=ph["index"], title=ph["title"], left=left, role=role),
                     icon=":material/celebration:", duration="long")
    if items and all(progress.get(key) for key, *_ in items):
        completion_banner(role, planned, items, animate)


def completion_banner(role, planned, items, animate):
    user = auth.current_user() or {}
    name = user["name"].split()[0] if user.get("name") and not user.get("guest") else "champ"
    message = random.Random(f"{role}{name}").choice(ROADMAP_DONE)  # stable per student & career
    n_skills = sum(kind == "skill" for *_, kind in items)
    n_milestones = sum(kind == "milestone" for *_, kind in items)
    weeks = planned[-1]["end"]
    confetti = "".join(
        f'<span style="left:{(i * 37) % 100}%;background:{CONFETTI_COLORS[i % len(CONFETTI_COLORS)]};'
        f'animation-duration:{2.6 + (i % 5) * 0.45:.2f}s;animation-delay:{(i % 9) * 0.25:.2f}s;'
        f'width:{6 + i % 4}px;height:{10 + (i * 3) % 8}px"></span>'
        for i in range(36)
    ) if animate else ""
    steps = "".join(f"<li>{s.replace('**', '')}</li>" for s in NEXT_STEPS)
    st.html(f"""
<div class="cc-done {'cc-done--animate' if animate else ''}">
  <div class="cc-confetti">{confetti}</div>
  <div class="cc-trophy">🏆</div>
  <div class="cc-done__eyebrow">Roadmap complete</div>
  <h2>{html.escape(role)}</h2>
  <p class="cc-done__msg">{html.escape(message.format(name=name, role=role))}</p>
  <div class="cc-done__stats">
    <span><b>{n_skills}</b> skills learned</span>
    <span><b>{n_milestones}</b> milestones achieved</span>
    <span><b>~{weeks:g}</b> weeks of effort</span>
  </div>
  <div class="cc-done__next"><b>What's next?</b><ul>{steps}</ul></div>
</div>
<style>
.cc-done {{ position: relative; overflow: hidden; border-radius: 18px; padding: 28px 28px 22px; margin: 6px 0 14px;
  background: radial-gradient(circle at 80% 0%, rgba(217,169,62,.35), transparent 45%), linear-gradient(135deg, #1F4D3A, #2F7A55);
  color: #FBF7EE; text-align: center; box-shadow: 0 12px 32px rgba(31,77,58,.25); font-family: Inter, sans-serif; }}
.cc-done--animate {{ animation: cc-pop .8s cubic-bezier(.2,1.5,.4,1); }}
.cc-done h2 {{ margin: 2px 0 8px; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.7rem; color: #fff; }}
.cc-done__eyebrow {{ letter-spacing: .14em; text-transform: uppercase; font-size: .75rem; font-weight: 700; color: #D9A93E; }}
.cc-done__msg {{ max-width: 640px; margin: 0 auto 16px; font-size: 1.02rem; line-height: 1.55; color: rgba(251,247,238,.92); }}
.cc-trophy {{ font-size: 58px; line-height: 1; margin-bottom: 6px; display: inline-block; }}
.cc-done--animate .cc-trophy {{ animation: cc-bounce 1.4s ease-in-out 4; }}
.cc-done__stats {{ display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; margin-bottom: 16px; }}
.cc-done__stats span {{ background: rgba(251,247,238,.12); border: 1px solid rgba(251,247,238,.2); border-radius: 999px;
  padding: 6px 14px; font-size: .9rem; }}
.cc-done__stats b {{ color: #fff; font-size: 1.05rem; }}
.cc-done__next {{ text-align: left; max-width: 560px; margin: 0 auto; background: rgba(0,0,0,.12); border-radius: 12px;
  padding: 12px 18px; font-size: .92rem; }}
.cc-done__next ul {{ margin: 6px 0 0; padding-left: 18px; }}
.cc-confetti span {{ position: absolute; top: -20px; border-radius: 2px; opacity: .95; animation: cc-fall linear 2 both; }}
@keyframes cc-pop {{ 0% {{ transform: scale(.85); opacity: 0; }} 100% {{ transform: scale(1); opacity: 1; }} }}
@keyframes cc-bounce {{ 0%, 100% {{ transform: translateY(0) rotate(0); }} 30% {{ transform: translateY(-14px) rotate(-8deg); }}
  60% {{ transform: translateY(-6px) rotate(6deg); }} }}
@keyframes cc-fall {{ 0% {{ transform: translateY(0) rotate(0); opacity: 1; }}
  100% {{ transform: translateY(560px) rotate(720deg); opacity: 0; }} }}
@media (prefers-reduced-motion: reduce) {{ .cc-done, .cc-trophy, .cc-confetti span {{ animation: none !important; }}
  .cc-confetti {{ display: none; }} }}
</style>
""")


# =================================================================
# Learning progress: "mark as learned", per chosen career
# =================================================================
def saved_roadmap_id(data):
    """The saved roadmap for THIS career, or None. Tracking is only possible once it's saved."""
    user = auth.current_user() or {}
    if user.get("guest") or not user.get("id"):
        return None
    return db.find_roadmap(user["id"], data["chosen_role"])


def load_progress(data):
    """Ticks for this career only (empty until the roadmap is saved to My roadmaps)."""
    rid = saved_roadmap_id(data)
    return db.get_progress(rid) if rid else {}


def render_roadmap(data):
    profile, planned, roadmap, role = data["profile"], data["planned"], data["roadmap"], data["chosen_role"]
    total, target = planned[-1]["end"], data["target_weeks"]
    tracking = saved_roadmap_id(data) is not None
    progress = load_progress(data)
    view = core.with_learned(planned, progress)          # planned + which skills are marked learned
    items = core.progress_items(planned)
    n_done = sum(bool(progress.get(key)) for key, *_ in items)
    n_skills = sum(len(p["skills"]) for p in planned)
    n_have = sum(s["have"] for p in planned for s in p["skills"])
    n_learned = sum(s["learned"] for p in view for s in p["skills"])
    covered = n_have + n_learned
    color = theme.GREEN_700

    theme.cards([
        ("Estimated time", f"{total:g} weeks", f"your target: {target} weeks"),
        ("Study pace", f"{profile['hours_per_week']} h/week", profile["experience"]),
        ("Skills covered", f"{covered} of {n_skills}", f"{n_have} already had · {n_learned} learned"),
        ("Your progress", f"{n_done / len(items):.0%}" if tracking and items else "—",
         f"{n_done} of {len(items)} skills & milestones done" if tracking
         else "save to My roadmaps to start tracking"),
    ], highlight_first=False)
    st.progress(covered / n_skills if n_skills else 0, text=f"Readiness for {role}: {covered / n_skills:.0%}"
                if n_skills else None)
    if items and n_done == len(items):
        st.success(f"Roadmap complete! You've finished every skill and milestone for {role}. "
                   "Open it in **My roadmaps** for your next steps.", icon=":material/trophy:")

    if total > target:
        needed = min(40, int(profile["hours_per_week"] * total / target + 0.999))
        st.warning(f"At {profile['hours_per_week']} h/week this plan takes about {total:g} weeks, more than your "
                   f"{profile['timeline']} target. About {needed} h/week would get you there on time.")
    else:
        st.success(f"At {profile['hours_per_week']} h/week you can finish in about {total:g} weeks, "
                   f"within your {profile['timeline']} target.")

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("#### Your path, phase by phase")
        st.graphviz_chart(viz.roadmap_dot(view, role, data["career"], profile["skills"], color=color),
                          width="stretch")
        st.caption("✔ = skills you already had or have marked as learned · ○ = to learn. "
                   "The yellow notes are the milestone that shows a phase is done.")
    with c2:
        st.markdown("#### Timeline")
        st.altair_chart(viz.chart_gantt(planned, target, color), width="stretch")
        st.markdown("#### Done so far in each phase")
        done_view = [dict(p, skills=[dict(s, have=s["have"] or s["learned"]) for s in p["skills"]]) for p in view]
        st.altair_chart(viz.chart_phase_coverage(done_view), width="stretch")
        learned = {s["name"] for p in view for s in p["skills"] if s["learned"]}
        gaps = [g for g in roadmap.get("skill_gaps", []) if g not in learned]
        if gaps:
            st.markdown("#### Top skills to learn next")
            theme.pills(gaps)

    st.markdown("#### This week's plan")
    days = st.columns(7)
    for col, item in zip(days, roadmap.get("weekly_plan", [])):
        day, _, rest = str(item).partition(":")
        with col.container(border=True):
            st.markdown(f"**{day}**")
            st.caption(rest.strip() or day)

    render_study_materials(data, view, tracking)


def render_study_materials(data, view, tracking):
    """Study materials per phase. Marking skills as learned happens only in My roadmaps, once saved."""
    role = data["chosen_role"]
    st.markdown("#### :material/local_library: Study materials")
    if auth.is_guest():
        st.info("Sign in and save this roadmap to **My roadmaps** to mark skills as learned and track your "
                "progress.", icon=":material/lock:")
    elif tracking:
        with st.container(border=True):
            st.markdown(f":material/bookmark_added: **{role} is saved in My roadmaps.** Open it there to mark "
                        "skills and milestones as learned.")
            if st.button("Track my progress in My roadmaps", type="primary", icon=":material/checklist:",
                         key="open_my_roadmaps"):
                st.session_state.open_roadmap_id = saved_roadmap_id(data)
                st.switch_page("app_pages/my_roadmaps.py")
    else:
        with st.container(border=True):
            st.markdown(f":material/bookmark_add: **Want to track your progress for {role}?** Save this roadmap "
                        "to My roadmaps, then mark each skill and milestone as learned there.")
            st.button("Save to My roadmaps to start tracking", type="primary", icon=":material/bookmark_add:",
                      key="save_to_track", on_click=_save, args=(data,))
    first_open = next((ph["index"] for ph in view
                       if any(not s["have"] and not s["learned"] for s in ph["skills"])), None)
    for ph in view:
        todo = [s for s in ph["skills"] if not s["have"]]
        label = f"Phase {ph['index']} · {ph['title']}"
        if not todo:
            st.caption(f":material/check_circle: {label}: you already have these skills")
            continue
        with st.expander(f"{label} ({len(todo)} skills to learn)", expanded=ph["index"] == first_open):
            for s in todo:
                st.markdown(f"**{s['name']}**" + ("  :green[✔ learned]" if s["learned"] else ""))
                st.markdown("\n".join(f"- {resources.markdown_line(r)}" for r in resources.for_skill(s["name"])))

def render_prep(data):
    roadmap, role = data["roadmap"], data["chosen_role"]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(f"#### :material/construction: Project ideas for {role}")
        for item in roadmap.get("project_ideas", []):
            st.write(f"- {item}")
        st.markdown("#### :material/route: Roadmap summary")
        for item in roadmap.get("learning_roadmap", []):
            st.write(f"- {item}")
    with c2:
        st.markdown("#### :material/record_voice_over: Interview questions to practise")
        for i, item in enumerate(roadmap.get("interview_questions", []), 1):
            st.write(f"{i}. {item}")


# =================================================================
# "How the AI decided" (unchanged algorithm walkthrough)
# =================================================================
def render_algorithm(res):
    model, vectorizer, label_encoder = core.load_artifacts()
    exp, classes, results = res["explanation"], res["classes"], res["results"]
    top = results[0]
    matches = res["matches"]

    st.markdown("#### The pipeline")
    stats = {
        "n_skills": len(matches),
        "n_recognised": sum(m["how"] != "none" for m in matches),
        "n_fuzzy": sum(m["how"] == "fuzzy" for m in matches),
        "n_nonzero": len(exp["tfidf"]) if exp else 0,
        "n_features": len(vectorizer.vocabulary_),
        "ml_used": exp is not None,
        "top_votes": exp["vote_counts"][exp["top_index"]] if exp else 0,
        "top_career_short": ck.CLASS_SHORT.get(classes[exp["top_index"]], "") if exp else "",
        "top_career": classes[exp["top_index"]] if exp else top["career"],
        "n_roles": len(ck.ROLES), "ml_pct": round(res["ml_weight"] * 100), "top_role": top["role"],
    }
    st.graphviz_chart(viz.pipeline_dot(stats), width="stretch")

    st.markdown("#### Step 1 · Cleaning and matching your skills")
    if matches:
        how_label = {"exact": "✅ Recognised", "fuzzy": "🔧 Typo-corrected", "none": "➖ Not in model vocabulary"}
        st.dataframe(pd.DataFrame([{
            "You wrote": m["input"], "Model token": m["token"] or "—", "Result": how_label[m["how"]],
        } for m in matches]), hide_index=True, width="stretch")
        st.caption("Skills the model doesn't know still count toward role matching (the Skill overlap part of the score).")
    else:
        st.info("You didn't enter any skills, so only your profile was used.")

    if exp is None:
        st.warning("The Random Forest needs at least one recognised skill. Add skills from the list to see "
                   "the model's reasoning.")
        render_blend(res)
        return

    top_class = classes[exp["top_index"]]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Step 2 · TF-IDF: turning skills into numbers")
        st.altair_chart(viz.chart_tfidf(exp["tfidf"]), width="stretch")
        st.caption("Each skill becomes a weight. Skills that are rarer across the dataset get a higher weight, "
                   "because they say more about the career.")
    with c2:
        st.markdown("#### Step 4 · Which skills mattered most")
        if exp["influence"]:
            st.altair_chart(viz.chart_influence(exp["influence"], top_class), width="stretch")
            st.caption(f"We removed each skill in turn and re-ran the model. A long green bar means that skill "
                       f"strongly supports {top_class}; red means it pulls away from it.")
        else:
            st.info("Add two or more skills to see how each one shifts the prediction.")

    st.markdown("#### Step 3 · Random Forest: 200 trees vote")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.altair_chart(viz.chart_forest_votes(classes, exp["votes"]), width="stretch")
        st.caption("Each square is one decision tree, coloured by the career it voted for. Hover to see the tree number.")
    with c2:
        st.altair_chart(viz.chart_probabilities(classes, exp["probs"]), width="stretch")
        st.caption("The forest's probability is the average of all 200 trees' leaf probabilities.")

    render_tree_explorer(res)

    st.markdown("#### Step 6 · The big picture: a simplified decision tree")
    surrogate = core.load_surrogate()
    X = vectorizer.transform([res["model_text"]])
    path = rec.surrogate_path(surrogate["tree"], X)
    st.graphviz_chart(viz.surrogate_dot(surrogate["tree"], vectorizer.get_feature_names_out(), classes, path),
                      width="stretch")
    m1, m2, m3 = st.columns(3)
    m1.metric("Agrees with the forest", f"{surrogate['fidelity']:.0%}")
    m2.metric("Accuracy on dataset", f"{surrogate['accuracy']:.0%}")
    m3.metric("Training rows", surrogate["n_rows"])
    st.caption("A 200-tree forest is too big to draw, so this 4-level tree was trained to imitate it. "
               "Your path is drawn in bold and ends at ★ YOU ★. It's a readable summary, not the model itself.")

    render_blend(res)


@st.fragment
def render_tree_explorer(res):
    """Fragment: changing the tree only reruns this block."""
    model, vectorizer, label_encoder = core.load_artifacts()
    exp, classes = res["explanation"], res["classes"]
    X = vectorizer.transform([res["model_text"]])
    default = rec.default_tree_index(exp["votes"], exp["top_index"], model, X)

    st.markdown("#### Step 5 · Inside one decision tree")
    c1, c2 = st.columns([1, 3])
    with c1:
        idx = st.number_input("Tree number (0-199)", 0, len(model.estimators_) - 1, default,
                              help="We start with the shortest tree that agrees with the forest.")
        vote = classes[exp["votes"][idx]]
        st.metric("This tree voted", ck.CLASS_SHORT.get(vote, vote))
        agree = exp["vote_counts"][exp["top_index"]]
        st.caption(f"{agree} of 200 trees agree with the final answer. Each tree was trained on a random sample "
                   f"of the data and features, so they ask different questions.")
    with c2:
        steps = rec.tree_path(model.estimators_[idx], X, vectorizer.get_feature_names_out(), classes)
        st.graphviz_chart(viz.tree_path_dot(steps, idx), width="stretch")
    st.caption("Each box is a question about one skill. Its colour shows which career was most common among "
               "training students at that point, so you can watch the tree narrow down.")


def render_blend(res):
    st.markdown("#### Step 7 · Blending the ML prediction with your profile")
    w = res["ml_weight"]
    fw = rec.FIT_WEIGHTS
    st.latex(
        rf"\text{{score}} = {w:.2f}\times\text{{ML}} + {1 - w:.2f}\times\big("
        rf"{fw['interests']:.2f}\,\text{{interests}} + {fw['work_style']:.2f}\,\text{{work style}}"
        rf" + {fw['subjects']:.2f}\,\text{{subjects}} + {fw['skills']:.2f}\,\text{{skills}} + {fw['priorities']:.2f}\,\text{{priorities}}\big)"
    )
    st.caption("ML = the forest's probability for the role's career area, scaled so the top area counts as 1. "
               "Each profile part is a 0–1 overlap between your answers and the role's profile. "
               "The model only knows 6 broad areas; the profile is what separates, for example, "
               "Data Analyst from Data Engineer.")
