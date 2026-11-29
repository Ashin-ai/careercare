"""
Shared, cached building blocks used by several pages.

Settings (environment variables or .streamlit/secrets.toml):
  ANTHROPIC_API_KEY   enables the live AI mentor and live GenAI roadmaps
  USE_LIVE_GENAI=1    generate roadmaps with the LLM instead of the offline catalog
  CLAUDE_MODEL        model for the AI mentor (default: claude-opus-5)
"""

import json
import os

import joblib
import streamlit as st

import career_knowledge as ck
import recommender as rec
from genai_roadmap import generate_roadmap, generate_roadmap_offline

MODEL_FILES = ("rf_model.joblib", "vectorizer.joblib", "label_encoder.joblib")


def setting(name, default=None):
    """Read a setting from the environment first, then Streamlit secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except Exception:  # no secrets.toml
        return default


def api_key():
    return setting("ANTHROPIC_API_KEY")


def live_roadmaps():
    return setting("USE_LIVE_GENAI") == "1" and bool(api_key())


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_FILES[0])
    vectorizer = joblib.load(MODEL_FILES[1])
    label_encoder = joblib.load(MODEL_FILES[2])
    return model, vectorizer, label_encoder


@st.cache_resource
def load_surrogate():
    model, vectorizer, label_encoder = load_artifacts()
    return rec.build_surrogate(model, vectorizer, label_encoder)


def reload_models():
    """Call after retraining so every session picks up the new model."""
    load_artifacts.clear()
    load_surrogate.clear()


@st.cache_data(show_spinner=False, max_entries=500)
def get_roadmap(career, skills_text, profile_json, role, live):
    """Cached so switching between roles (or reruns) doesn't regenerate."""
    profile = json.loads(profile_json)
    if not live:
        return generate_roadmap_offline(career, skills_text, profile, role), None
    try:
        return generate_roadmap(career, skills_text, profile, role), None
    except Exception as e:  # network / key / JSON problems -> offline plan
        return generate_roadmap_offline(career, skills_text, profile, role), str(e)


def clean_phases(roadmap, role):
    """Use the LLM's phases if well-formed, otherwise the catalog's phases for the role."""
    phases = []
    for ph in roadmap.get("roadmap_phases") or []:
        if not isinstance(ph, dict) or not ph.get("title"):
            continue
        try:
            weeks = float(ph.get("weeks", 4))
        except (TypeError, ValueError):
            weeks = 4.0
        skills = ph.get("skills") or []
        phases.append({
            "title": str(ph["title"]),
            "weeks": max(1.0, weeks),
            "skills": [str(s) for s in skills] if isinstance(skills, list) else [str(skills)],
            "milestone": str(ph.get("milestone", "")),
        })
    return phases or ck.ROLES_BY_NAME[role]["phases"]


def build_plan(profile, profile_json, role):
    """Everything role-specific the roadmap, prep, PDF and mentor need, for one chosen role."""
    info = ck.ROLES_BY_NAME[role]
    roadmap, error = get_roadmap(info["career"], ", ".join(profile["skills"]), profile_json, role, live_roadmaps())
    planned = rec.plan_timeline(clean_phases(roadmap, role), profile["skills"],
                                profile["hours_per_week"], profile["experience"])
    return {"role": role, "career": info["career"], "roadmap": roadmap, "planned": planned, "error": error,
            "target_weeks": ck.TIMELINES[profile["timeline"]]}


def progress_items(planned):
    """Every tickable item of a roadmap: (key, phase index, text, kind). Skills the student
    already had aren't listed; each phase's milestone is. Keys are shared by every page."""
    items = []
    for ph in planned:
        for s in ph["skills"]:
            if not s["have"]:
                items.append((f"p{ph['index']}:skill:{s['name']}", ph["index"], s["name"], "skill"))
        items.append((f"p{ph['index']}:milestone", ph["index"], ph["milestone"], "milestone"))
    return items


def with_learned(planned, progress):
    """Copy of planned phases where each skill also says whether it was marked as learned."""
    out = []
    for ph in planned:
        skills = [dict(s, learned=bool(progress.get(f"p{ph['index']}:skill:{s['name']}")) and not s["have"])
                  for s in ph["skills"]]
        out.append(dict(ph, skills=skills, milestone_done=bool(progress.get(f"p{ph['index']}:milestone"))))
    return out


def why_it_fits(result, profile, ml_used):
    """Plain-language reasons a role matches this student."""
    info = ck.ROLES_BY_NAME[result["role"]]
    reasons = []
    liked = [ck.INTERESTS[i] for i in profile["interests"] if i in info["interests"]]
    if liked:
        reasons.append("you enjoy " + ", ".join(liked).lower())
    if result["skill_hits"]:
        reasons.append("you already have related skills (" + ", ".join(result["skill_hits"]) + ")")
    subj = [s for s in profile["subjects"] if s in info["subjects"]]
    if subj:
        reasons.append("it builds on " + ", ".join(subj))
    if result["raw_parts"]["work_style"] >= 0.75:
        reasons.append("your work style is a close match")
    if ml_used and result["ml_prob"] >= 0.3:
        reasons.append(f"the ML model rates {result['career']} at {result['ml_prob']:.0%}")
    return reasons
