"""
GenAI Roadmap Generator
------------------------
Takes a predicted career + the student's current skills and calls an LLM
(Anthropic Claude by default) to generate a personalized learning roadmap,
skill gaps, project ideas, interview questions, and a weekly plan.

Requires an API key set as an environment variable:
    export ANTHROPIC_API_KEY="sk-ant-..."

If you'd rather use OpenAI, see the `provider="openai"` branch below —
just set OPENAI_API_KEY instead and pass provider="openai".
"""

from __future__ import annotations

import os
import json

import career_knowledge as ck


PROMPT_TEMPLATE = """You are a career mentor helping a student who has just received
an AI-generated career recommendation.

Predicted career area: {career}
Recommended specific role: {role}
Student's current skills: {skills}
Student profile:
{profile}

Write a personalized guidance plan as JSON with exactly these keys:
- "skill_gaps": list of 4-6 specific skills the student should learn next
- "roadmap_phases": list of 4-6 ordered phases toward job-readiness for the
  recommended role. Each phase is an object with keys "title" (short),
  "weeks" (number, assuming ~10 study hours per week), "skills" (list of 2-4
  skills learned in that phase) and "milestone" (one concrete deliverable
  that proves the phase is done). Skip or shorten what the student already knows.
- "learning_roadmap": the same phases as short strings, e.g.
  "Weeks 1-4: Learn X and Y"
- "project_ideas": list of 3 project ideas suited to this role, the
  student's interests and their current level
- "interview_questions": list of 5 interview questions typically asked for
  this role
- "weekly_plan": list of 7 short strings, one per day (Mon-Sun), each
  describing what to focus on that day, fitting the student's weekly hours

Respond with ONLY the JSON object, no other text, no markdown fences.
"""


def describe_profile(profile: dict | None) -> str:
    if not profile:
        return "- (not provided)"
    interests = [ck.INTERESTS.get(k, k) for k in profile.get("interests", [])]
    traits = profile.get("traits", {})
    lines = [
        f"- Education: {profile.get('education', '-')}, field: {profile.get('field', '-')}",
        f"- Experience level: {profile.get('experience', '-')}",
        f"- Interests: {', '.join(interests) or '-'}",
        f"- Favourite subjects: {', '.join(profile.get('subjects', [])) or '-'}",
        "- Work style (1-5): " + ", ".join(f"{ck.TRAITS[t][0]} {v}" for t, v in traits.items() if t in ck.TRAITS),
        f"- Priorities: {', '.join(profile.get('priorities', [])) or '-'}",
        f"- Available time: {profile.get('hours_per_week', 10)} hours/week, target: job-ready in {profile.get('timeline', '-')}",
    ]
    if profile.get("goal"):
        lines.append(f"- Goal in their own words: {profile['goal']}")
    return "\n".join(lines)


def build_prompt(career: str, skills: str, profile: dict | None = None, role: str | None = None) -> str:
    return PROMPT_TEMPLATE.format(
        career=career, role=role or career, skills=skills, profile=describe_profile(profile)
    )


def generate_roadmap(career: str, skills: str, profile: dict | None = None,
                     role: str | None = None, provider: str = "anthropic") -> dict:
    """
    Calls an LLM to generate the roadmap. Returns a dict matching the
    schema described in PROMPT_TEMPLATE.
    """
    prompt = build_prompt(career, skills, profile, role)

    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = "".join(
            block.text for block in response.content if block.type == "text"
        )

    elif provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.choices[0].message.content

    else:
        raise ValueError(f"Unknown provider: {provider}")

    # Strip accidental markdown fences before parsing
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def generate_roadmap_offline(career: str, skills: str, profile: dict | None = None,
                             role: str | None = None) -> dict:
    """
    Fallback/demo mode that requires no API key. Builds the roadmap from the
    curated role catalog in career_knowledge.py, personalised with the
    student's existing skills and weekly hours.
    Swap this out for generate_roadmap() once you have an API key.
    """
    from recommender import has_skill, split_skills

    role_info = ck.ROLES_BY_NAME.get(role) or (ck.roles_for_career(career) or ck.ROLES)[0]
    user_skills = split_skills(skills)
    phases = role_info["phases"]

    gaps = []
    for ph in phases:
        for s in ph["skills"]:
            if not has_skill(s, user_skills) and s not in gaps:
                gaps.append(s)

    learning, week = [], 0
    for ph in phases:
        learning.append(f"Weeks {week + 1}-{week + ph['weeks']}: {ph['title']} - "
                        f"{', '.join(ph['skills'])}")
        week += ph["weeks"]

    # Weekly plan built around the first phase that still has skills to learn
    focus = next((ph for ph in phases if any(not has_skill(s, user_skills) for s in ph["skills"])), phases[-1])
    todo = [s for s in focus["skills"] if not has_skill(s, user_skills)] or focus["skills"]
    hours = (profile or {}).get("hours_per_week", 10)
    split = [0.15, 0.15, 0.15, 0.15, 0.15, 0.2, 0.05]
    h = [max(0.5, round(hours * f * 2) / 2) for f in split]
    a, b = todo[0], todo[1 % len(todo)]
    weekly = [
        f"Mon ({h[0]:g}h): Learn the core ideas of {a}",
        f"Tue ({h[1]:g}h): Practice exercises on {a}",
        f"Wed ({h[2]:g}h): Learn the core ideas of {b}",
        f"Thu ({h[3]:g}h): Apply {a} and {b} in your project",
        f"Fri ({h[4]:g}h): Keep building toward: {focus['milestone']}",
        f"Sat ({h[5]:g}h): Review the week + 1 mock interview question",
        f"Sun ({h[6]:g}h): Rest, reflect and plan next week",
    ]

    return {
        "role": role_info["name"],
        "skill_gaps": gaps[:6],
        "roadmap_phases": phases,
        "learning_roadmap": learning,
        "project_ideas": role_info["projects"],
        "interview_questions": role_info["interview"],
        "weekly_plan": weekly,
    }


if __name__ == "__main__":
    # Demo run (offline, no API key needed)
    result = generate_roadmap_offline(
        career="Artificial Intelligence",
        skills="Python, Machine Learning, Statistics",
        role="Machine Learning Engineer",
    )
    print(json.dumps(result, indent=2))
