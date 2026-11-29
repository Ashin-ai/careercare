"""Study materials: every roadmap skill gets links, and they show up in the PDF and the mentor."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import career_knowledge as ck
import resources


def all_skills():
    return sorted({s for role in ck.ROLES for ph in role["phases"] for s in ph["skills"]})


def test_every_roadmap_skill_has_resources():
    for skill in all_skills():
        res = resources.for_skill(skill)
        assert 1 <= len(res) <= 3, skill
        for r in res:
            assert r["url"].startswith("https://"), (skill, r)
            assert r["kind"] in resources.KIND_LABEL


def test_most_skills_have_curated_links():
    skills = all_skills()
    curated = [s for s in skills if resources.for_skill(s)[0]["kind"] != "search"]
    assert len(curated) / len(skills) > 0.95


def test_word_boundaries():
    assert "javascript" in resources.for_skill("JavaScript")[0]["url"]
    assert "github" in resources.for_skill("GitHub Actions / Jenkins")[0]["url"]  # not the Git book
    assert resources.for_skill("Algorithms")[0]["kind"] != "search"               # plural matches
    assert resources.for_skill("Underwater basket weaving")[0]["kind"] == "search"  # fallback


def test_pdf_and_mentor_include_study_materials():
    import recommender as rec
    import mentor
    from genai_roadmap import generate_roadmap_offline
    from pdf_report import build_report

    p = {"education": "Graduate", "field": "Other", "experience": "Complete beginner", "skills": ["Python"],
         "interests": ["data"], "subjects": [], "chosen_subjects": [], "priorities": [], "goal": "",
         "traits": {k: 3 for k in ck.TRAITS}, "hours_per_week": 10, "timeline": "6 months"}
    rm = generate_roadmap_offline("Data Science", "Python", p, "Data Analyst")
    planned = rec.plan_timeline(rm["roadmap_phases"], p["skills"], 10, "Complete beginner")
    results, _ = rec.score_roles(p, None, [])

    import io
    from pypdf import PdfReader
    pdf = build_report(p, results, "Data Analyst", planned, rm, [], "Test")
    reader = PdfReader(io.BytesIO(pdf))
    assert "Study materials" in "".join(page.extract_text() for page in reader.pages)
    links = [a.get_object()["/A"]["/URI"] for page in reader.pages for a in page.get("/Annots", [])
             if "/A" in a.get_object()]
    assert links and all(u.startswith("https://") for u in links)  # clickable links present

    ctx = {"chosen_role": "Data Analyst", "career": "Data Science", "match": 0.7, "profile": p,
           "planned": planned, "roadmap": rm, "results": [], "target_weeks": 26}
    answer = mentor.offline_answer("Which books or courses should I use?", ctx)
    assert "https://" in answer
    assert "https://" in mentor.build_context(ctx)
