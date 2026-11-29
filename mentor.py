"""
AI career mentor.

Live mode (ANTHROPIC_API_KEY set): streams answers from Claude, grounded in the
student's profile, chosen career and roadmap. Server-side fallbacks are
enabled so a rare safety decline is retried on another model instead of
failing the chat.

Local mode (Ollama running on this computer): free and private; a local model
answers with the same context. No API key needed.

Offline mode: answers common questions (what to learn first, maths, time,
projects, interviews, internships, comparisons, study materials) from the
role catalog.
"""

import re

import career_knowledge as ck
import resources

DEFAULT_MODEL = "claude-opus-5"

SUGGESTED_QUESTIONS = [
    "What should I learn first?",
    "Can I do this without strong maths?",
    "Which projects will impress recruiters?",
    "How do I land an internship?",
    "How long until I'm job-ready?",
    "Which books or courses should I use?",
]


def _study_context(planned):
    lines = []
    for ph in resources.for_planned(planned):
        for s in ph["skills"]:
            lines.append(f"  {s['name']}: " + "; ".join(f"{r['title']} <{r['url']}>" for r in s["resources"]))
    return "\n".join(lines) or "  (the student already has every skill in this roadmap)"


def build_context(ctx):
    """ctx: the chosen-career data dict from student_ui.chosen_data() (or a saved roadmap)."""
    if not ctx:
        return "The student hasn't run the career finder yet, so you don't know their profile."
    p = ctx["profile"]
    phases = "\n".join(
        f"  {ph['index']}. {ph['title']} (weeks {ph['start'] + 1:g}-{ph['end']:g}): "
        + ", ".join(s["name"] + (" [already has]" if s["have"] else "") for s in ph["skills"])
        + f" | milestone: {ph['milestone']}"
        for ph in ctx["planned"]
    )
    traits = ", ".join(f"{ck.TRAITS[k][0]} {v}/5" for k, v in p.get("traits", {}).items() if k in ck.TRAITS)
    options = ", ".join(f"{r['role']} ({r['score']:.0%})" for r in ctx.get("results", []) if r["role"] != ctx["chosen_role"])
    return f"""Student: {ctx.get('student') or 'the student'}
Education: {p.get('education')} in {p.get('field')}; experience: {p.get('experience')}
Skills: {', '.join(p.get('skills', [])) or 'none listed'}
Interests: {', '.join(ck.INTERESTS.get(i, i) for i in p.get('interests', [])) or 'none listed'}
Favourite subjects: {', '.join(p.get('chosen_subjects', [])) or 'none listed'}
Work style: {traits}
Priorities: {', '.join(p.get('priorities', [])) or 'none listed'}
Time: {p.get('hours_per_week')} hours/week, wants to be job-ready in {p.get('timeline')}
Goal: {p.get('goal') or 'not given'}

Chosen career: {ctx['chosen_role']} (area: {ctx['career']}, {ctx['match']:.0%} match)
Other top options: {options}
Roadmap (about {ctx['planned'][-1]['end']:g} weeks):
{phases}
Project ideas: {'; '.join(ctx['roadmap'].get('project_ideas', []))}
Curated study materials (real, checked links) for the skills still to learn:
{_study_context(ctx['planned'])}"""


SYSTEM_PROMPT = """You are a friendly, practical career mentor inside a career-guidance web app for students \
in India. The app has already recommended careers using a machine-learning model and built a roadmap; \
the student's details are below. Answer their questions about careers, skills, learning, projects, \
internships and job search.

- Ground your advice in the student's profile, chosen career and roadmap. Refer to specific phases, \
skills and milestones when useful.
- Be encouraging but honest about difficulty and trade-offs.
- Keep answers short and scannable: a direct answer first, then a few concrete steps or bullets. \
Use Markdown.
- When recommending courses, books or websites, prefer the curated study materials in the context and \
include their links. Never invent URLs; if nothing curated fits, name the resource without a link.
- For salaries or market figures, give rough ranges and say they vary by city, company and year.
- If the question is unrelated to careers or learning, say briefly that you can only help with career topics.
- Latency-sensitive; begin your visible answer immediately.

<student_context>
{context}
</student_context>"""


# -----------------------------------------------------------------
# Link safety: only curated, checked links reach the student
# -----------------------------------------------------------------
MD_LINK = re.compile(r"\[([^\]\n]{1,200})\]\((https?://[^)\s]+)\)")
ANGLE_URL = re.compile(r"<(https?://[^>\s]+)>")
BARE_URL = re.compile(r"(?<![(\w/<])https?://[^\s)\]>]+")


def _norm(url):
    return url.strip().rstrip("/.,;:!?").lower().replace("://www.", "://")


ALLOWED_URLS = {_norm(r["url"]) for _, items in resources.LIBRARY for r in items}


def _allowed(url):
    u = _norm(url)
    # curated links, plus the YouTube / Coursera search links the app generates itself
    return u in ALLOWED_URLS or u.startswith(("https://youtube.com/results?", "https://coursera.org/search?"))


def clean_links(text):
    """Keep curated links; turn any other link into plain text (models sometimes invent URLs)."""
    text = MD_LINK.sub(lambda m: m.group(0) if _allowed(m.group(2)) else f"**{m.group(1)}**", text)
    text = ANGLE_URL.sub(lambda m: m.group(0) if _allowed(m.group(1)) else "", text)
    return BARE_URL.sub(lambda m: m.group(0) if _allowed(m.group(0)) else "", text)


def safe_stream(chunks, hold_limit=400):
    """Stream text through clean_links, holding back only an unfinished link until it's complete."""
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        cut = len(buffer)
        open_bracket = buffer.rfind("[")
        if open_bracket != -1 and not MD_LINK.search(buffer, open_bracket) and len(buffer) - open_bracket < hold_limit:
            cut = min(cut, open_bracket)           # a [link](...) may still be arriving
        # The last unfinished word could be a URL still arriving ("h", "htt", "https://hug…")
        url_start = re.search(r"[A-Za-z0-9:/._~%?#=&+@!$'*,;-]*$", buffer).start()
        tail = buffer[url_start:]
        if tail and (tail.startswith("http") or "https://".startswith(tail)) \
                and not any(m.start(2) == url_start for m in MD_LINK.finditer(buffer)):
            # if it's inside a [text](url), hold from the "[" so the whole link is checked together
            inside_md = buffer[max(0, url_start - 2):url_start] == "]("
            if inside_md:
                url_start = buffer.rfind("[", 0, url_start)
            elif buffer[url_start - 1:url_start] == "<":
                url_start -= 1                     # keep "<url>" together
            cut = min(cut, url_start)
        if buffer.endswith("<"):
            cut = min(cut, len(buffer) - 1)        # might be the start of "<https://…>"
        if cut:
            yield clean_links(buffer[:cut])
            buffer = buffer[cut:]
    if buffer:
        yield clean_links(buffer)


# -----------------------------------------------------------------
# Live (Claude)
# -----------------------------------------------------------------
def stream_live(history, ctx, api_key, model=None):
    """Yield text chunks from Claude. history: [{"role": "user"|"assistant", "content": str}, ...]."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    system = SYSTEM_PROMPT.format(context=build_context(ctx))
    try:
        with client.beta.messages.stream(
            model=model or DEFAULT_MODEL,
            max_tokens=16000,
            system=system,
            messages=history,
            betas=["server-side-fallback-2026-07-01"],
            # fallbacks: retry a policy decline on Anthropic's recommended fallback model
            # effort low: chat replies should be quick and concise
            extra_body={"fallbacks": "default", "output_config": {"effort": "low"}},
        ) as stream:
            yield from safe_stream(stream.text_stream)
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            yield "\n\nI can't help with that one. Could you rephrase it as a career or learning question?"
        elif final.stop_reason == "max_tokens":
            yield "\n\n_(Answer cut short. Ask me to continue.)_"
    except anthropic.AuthenticationError:
        yield "⚠️ The Anthropic API key isn't valid, so I switched to offline answers.\n\n"
        yield from stream_offline(history[-1]["content"], ctx)
    except anthropic.RateLimitError:
        yield "⚠️ The AI service is busy right now. Please try again in a minute."
    except anthropic.APIConnectionError:
        yield "⚠️ I couldn't reach the AI service (no internet?), so here's an offline answer.\n\n"
        yield from stream_offline(history[-1]["content"], ctx)
    except anthropic.APIStatusError as e:
        yield f"⚠️ The AI service returned an error ({e.status_code}). Please try again."


# -----------------------------------------------------------------
# Local model (Ollama): free, private, runs on this computer
# -----------------------------------------------------------------
OLLAMA_DEFAULT_URL = "http://localhost:11434"
# Preferred models, best first; the first one that's installed is used
OLLAMA_PREFERRED = ["qwen2.5:7b", "llama3.1:8b", "gemma3:4b", "llama3.2:3b", "qwen2.5:3b"]


def ollama_models(url=OLLAMA_DEFAULT_URL, timeout=1.5):
    """Names of installed models, or None if Ollama isn't running."""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        return None


def pick_ollama_model(installed, wanted=None):
    if not installed:
        return None
    if wanted:
        return next((m for m in installed if m == wanted or m.split(":")[0] == wanted), None)
    for name in OLLAMA_PREFERRED:
        if name in installed:
            return name
    return installed[0]


def stream_ollama(history, ctx, model, url=OLLAMA_DEFAULT_URL):
    """Yield text chunks from a local Ollama model (streams newline-delimited JSON)."""
    import json
    import urllib.request

    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT.format(context=build_context(ctx))}] + history,
        "stream": True,
        # bigger context window so the full profile + roadmap fit; low temperature for factual advice
        "options": {"num_ctx": 8192, "temperature": 0.4},
    }
    req = urllib.request.Request(f"{url.rstrip('/')}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})

    def raw_chunks(r):
        for line in r:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            text = chunk.get("message", {}).get("content", "")
            if text:
                yield text
            if chunk.get("done"):
                break

    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            yield from safe_stream(raw_chunks(r))  # small models sometimes invent links
    except Exception as e:
        yield f"⚠️ The local AI model didn't respond ({e}), so here's an offline answer.\n\n"
        yield from stream_offline(history[-1]["content"], ctx)


# -----------------------------------------------------------------
# Offline
# -----------------------------------------------------------------
def _find_role(question):
    q = question.lower()
    for role in ck.ROLES:
        name = role["name"].lower()
        core_name = re.sub(r"\(.*?\)", "", name).strip()
        if core_name in q or name in q:
            return role
    return None


def offline_answer(question, ctx):
    q = question.lower()
    if not ctx:
        return ("I don't know your profile yet. Run the **Career finder** first, choose a career, "
                "and I'll give you advice for it. Add an Anthropic API key to chat about anything.")
    role = ck.ROLES_BY_NAME[ctx["chosen_role"]]
    planned = ctx["planned"]
    todo = [s["name"] for ph in planned for s in ph["skills"] if not s["have"]]
    first = next((ph for ph in planned if any(not s["have"] for s in ph["skills"])), planned[0])
    other = _find_role(question)

    if other and other["name"] != role["name"]:
        a, b = role, other
        a_skills = {s for ph in a["phases"] for s in ph["skills"]}
        b_skills = {s for ph in b["phases"] for s in ph["skills"]}
        shared = sorted(a_skills & b_skills)
        return (f"**{a['name']} vs {b['name']}**\n\n"
                f"- **{a['name']}**: {a['summary']} About {sum(p['weeks'] for p in a['phases'])} weeks at 10 h/week.\n"
                f"- **{b['name']}**: {b['summary']} About {sum(p['weeks'] for p in b['phases'])} weeks at 10 h/week.\n\n"
                f"Shared skills: {', '.join(shared) if shared else 'few; these paths are quite different'}.\n\n"
                f"Your coding / maths / creativity ratings fit {a['name']} "
                f"{'better' if _trait_gap(ctx, a) <= _trait_gap(ctx, b) else 'less well'} than {b['name']}.")
    if any(w in q for w in ("math", "maths", "statistic")):
        need = role["traits"]["math"]
        level = {1: "very little", 2: "basic", 3: "moderate", 4: "solid", 5: "strong"}[need]
        mine = ctx["profile"]["traits"]["math"]
        msg = f"**{role['name']}** usually needs **{level} maths** ({need}/5); you rated yourself {mine}/5.\n\n"
        if mine >= need:
            return msg + "You're already in a good place. Keep practising it through your projects."
        return msg + ("You can close the gap: spend 2–3 hours a week on the maths used in the role "
                      "(for example statistics and linear algebra basics on Khan Academy or NPTEL), "
                      "learning each topic just before you need it in your roadmap.")
    if any(w in q for w in ("book", "course", "resource", "material", "website", "link", "tutorial",
                            "video", "where can i learn", "where to learn", "study")):
        upcoming = [ph for ph in resources.for_planned(planned) if ph["skills"]][:2]
        if not upcoming:
            return "You already have every skill in this roadmap. Focus on projects and interview practice!"
        lines = []
        for ph in upcoming:
            lines.append(f"**Phase {ph['index']}: {ph['title']}**")
            for s in ph["skills"]:
                links = ", ".join(f"[{r['title']}]({r['url']})" for r in s["resources"][:2])
                lines.append(f"- **{s['name']}**: {links}")
        return ("Here are study materials for your next skills (all links are hand-picked; most are free):\n\n"
                + "\n".join(lines)
                + "\n\nThe **Roadmap** tab lists materials for every phase.")
    if any(w in q for w in ("first", "start", "begin")):
        skills = [s["name"] for s in first["skills"] if not s["have"]] or [s["name"] for s in first["skills"]]
        return (f"Start with **Phase {first['index']}: {first['title']}** (about {first['weeks']:g} weeks).\n\n"
                + "\n".join(f"- {s}: [{resources.for_skill(s)[0]['title']}]({resources.for_skill(s)[0]['url']})"
                            for s in skills)
                + f"\n\nYou'll know you're done when you can: **{first['milestone']}**.")
    if any(w in q for w in ("how long", "time", "job-ready", "job ready", "weeks", "months")):
        total, target = planned[-1]["end"], ctx.get("target_weeks", 26)
        verdict = "within" if total <= target else "a bit beyond"
        return (f"At {ctx['profile']['hours_per_week']} h/week your plan takes about **{total:g} weeks**, "
                f"{verdict} your target of {target} weeks. Adding a few hours a week, or skipping skills you "
                f"already know, shortens it.")
    if "project" in q or "portfolio" in q or "recruit" in q:
        return ("Projects that stand out for **" + role["name"] + "**:\n\n"
                + "\n".join(f"- {p}" for p in role["projects"])
                + "\n\nPut each on GitHub with a clear README, screenshots, and what you learned.")
    if "interview" in q:
        return "Common interview questions:\n\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(role["interview"], 1))
    if any(w in q for w in ("internship", "job", "apply", "resume", "cv")):
        return (f"To land an internship as a **{role['name']}**:\n\n"
                f"1. Finish at least Phase {min(2, len(planned))} and one portfolio project.\n"
                "2. Build a one-page resume: skills, 2–3 projects with results, links to GitHub/LinkedIn.\n"
                "3. Apply on LinkedIn, Internshala and company career pages; aim for 5–10 applications a week.\n"
                "4. Ask seniors and alumni for referrals; they get far more replies than cold applications.\n"
                "5. Practise the interview questions in your Projects & interview prep tab.")
    if any(w in q for w in ("skill", "learn", "gap")):
        return "Skills still to learn for **" + role["name"] + "**:\n\n" + "\n".join(f"- {s}" for s in todo[:10])
    return (f"Here's the short version for **{role['name']}**: {role['summary']}\n\n"
            f"Your next step is **Phase {first['index']}: {first['title']}**. Try asking me what to learn first, "
            "about maths, projects, interviews, internships or how long it takes.\n\n"
            "_Offline mode: add an Anthropic API key for full AI answers to any question._")


def _trait_gap(ctx, role):
    t = ctx["profile"]["traits"]
    return sum(abs(t[k] - role["traits"][k]) for k in ck.TRAITS)


def stream_offline(question, ctx):
    """Yield the offline answer word by word, so it streams like the live one."""
    for word in re.split(r"(\s+)", offline_answer(question, ctx)):
        yield word
