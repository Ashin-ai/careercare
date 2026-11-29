"""
End-to-end tests of the Streamlit app with AppTest (no browser needed).

Run from the project folder:  python -m pytest -q tests/test_app_flow.py
Uses a temporary database, so submissions.db and the model files are never touched.
"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(ROOT)
    monkeypatch.setenv("CAREER_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)  # offline mentor
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")   # ignore a real local Ollama
    monkeypatch.delenv("ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    import db
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    yield


def new_app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180)
    at.run()
    return at


def ok(at):
    assert not at.exception, [e.value for e in at.exception]


def button(at, label):
    return next(b for b in at.button if b.label == label)


def get_recommendation(at, choose=True):
    at.multiselect(key="pf_skills").set_value(["Machine Learning", "Deep Learning", "Statistics", "Python"])
    button(at, "Get my career recommendation").click()
    at.run()
    ok(at)
    res = at.session_state["result"]
    # nothing is pre-selected: the student must choose a career before any roadmap appears
    assert at.session_state["chosen_role"] is None
    assert not at.tabs and any("Choose a career above" in i.value for i in at.info)
    assert all(b.label == "Choose this career" for b in at.button if str(b.key).startswith("pick_"))
    if choose:  # pick the top match, like a student would
        at.button(key=f"pick_{res['results'][0]['role']}").click()
        at.run()
        ok(at)
        assert at.session_state["chosen_role"] == res["results"][0]["role"] and at.tabs
    return res


def test_first_admin_then_full_student_flow():
    at = new_app()
    ok(at)
    assert any("Create admin account" in b.label for b in at.button), "first-run admin form expected"

    # create the first admin through the form
    form_inputs = [t for t in at.text_input]
    form_inputs[0].set_value("Asha Admin")
    form_inputs[1].set_value("admin@example.com")
    form_inputs[2].set_value("password123")
    form_inputs[3].set_value("password123")
    button(at, "Create admin account").click()
    at.run()
    ok(at)
    assert at.session_state["user"]["role"] == "admin"
    assert any("Admin dashboard" in (m.value or "") for m in at.markdown), "admins land on the dashboard"

    # admins don't get the student pages (Career finder, My roadmaps, AI mentor)
    import db
    assert not any(t.key == "pf_skills" for t in at.multiselect)
    for student_page in ("app_pages/career_finder.py", "app_pages/my_roadmaps.py", "app_pages/ai_mentor.py"):
        try:
            at.switch_page(student_page).run()
        except Exception:
            continue  # not in the admin's navigation: refused
        assert not any(t.key == "pf_skills" for t in at.multiselect)
        assert not at.chat_input, f"{student_page} should not be available to admins"

    # the rest of the flow is a real student
    db.create_user("stu@example.com", "Stu Dent", "password123")
    at = new_app()
    next(t for t in at.text_input if t.label == "Email").set_value("stu@example.com")
    next(t for t in at.text_input if t.label == "Password").set_value("password123")
    button(at, "Sign in").click()
    at.run()
    ok(at)
    assert at.session_state["user"]["role"] == "student"

    # recommendation + choose a different career
    res = get_recommendation(at)
    top = res["results"][0]["role"]
    assert at.session_state["chosen_role"] == top
    second = res["results"][1]["role"]
    at.button(key=f"pick_{second}").click()
    at.run()
    ok(at)
    assert at.session_state["chosen_role"] == second
    # roadmap / prep now follow the chosen career
    assert any(second in (m.value or "") for m in at.markdown), "chosen career should appear in the page"

    # save to My roadmaps, then tick an item
    button(at, "Save to My roadmaps").click()
    at.run()
    ok(at)
    saved = db.list_roadmaps(at.session_state["user"]["id"])
    assert len(saved) == 1 and saved[0]["role"] == second

    at.switch_page("app_pages/my_roadmaps.py").run()
    ok(at)
    at.checkbox[0].check().run()
    ok(at)
    assert sum(db.get_progress(saved[0]["id"]).values()) == 1

    # AI mentor (offline)
    at.switch_page("app_pages/ai_mentor.py").run()
    ok(at)
    at.chat_input[0].set_value("What should I learn first?").run()
    ok(at)
    history = at.session_state[f"mentor_messages::{at.session_state['mentor_context']}"]
    assert history[-1]["role"] == "assistant" and "Phase" in history[-1]["content"]

    # students don't get staff pages
    assert at.session_state["user"]["role"] == "student"

    # thumbs down -> counselor review queue -> correction -> training example
    sid = res["submission_id"]
    db.save_feedback(sid, at.session_state["user"]["id"], second, res["results"][1]["career"], 0,
                     "Data Science", "I prefer analysis")
    db.create_user("coach@example.com", "Coach", "password123", role="counselor")
    at = new_app()
    next(t for t in at.text_input if t.label == "Email").set_value("coach@example.com")
    next(t for t in at.text_input if t.label == "Password").set_value("password123")
    button(at, "Sign in").click()
    at.run()
    ok(at)
    assert any("Counselor review" in (m.value or "") for m in at.markdown), "counselors land on the queue"
    assert db.get_submission_stats()["needs_review"] == 1
    button(at, "Save correction").click()
    at.run()
    ok(at)
    assert db.get_submission_stats()["needs_review"] == 0
    assert any(e["source"] == "override" for e in db.training_examples())
    at.switch_page("app_pages/model_performance.py").run()
    ok(at)

    # dashboard now counts the student's real recommendation (not the admin preview)
    stats = db.dashboard_stats()
    assert stats["total"] == 1 and stats["recent"][0]["student"] == "Stu Dent"


def test_admin_pages_render():
    import db
    db.init_db()
    db.create_user("root@example.com", "Root", "password123", role="admin")
    at = new_app()
    next(t for t in at.text_input if t.label == "Email").set_value("root@example.com")
    next(t for t in at.text_input if t.label == "Password").set_value("password123")
    button(at, "Sign in").click()
    at.run()
    ok(at)
    for p in ("app_pages/admin_dashboard.py", "app_pages/admin.py", "app_pages/model_performance.py"):
        at.switch_page(p).run()
        ok(at)
    # the review queue is counselor work: not in the admin's menu
    try:
        at.switch_page("app_pages/counselor.py").run()
        opened = any("Counselor review" in (m.value or "") for m in at.markdown)
    except Exception:
        opened = False
    assert not opened, "admins shouldn't have the Review queue"


def test_admin_can_delete_users():
    import db
    db.init_db()
    admin = db.create_user("root@example.com", "Root", "password123", role="admin")
    coach = db.create_user("coach@example.com", "Coach", "password123", role="counselor")
    stu = db.create_user("stu@example.com", "Stu", "password123")

    # the student has a recommendation and a saved roadmap with progress
    at = sign_in("stu@example.com")
    res = get_recommendation(at)
    at.button(key="save_to_track").click()
    at.run()
    rid = db.find_roadmap(stu["id"], res["results"][0]["role"])
    db.set_progress(rid, "p1:milestone", True)
    assert db.user_activity(stu["id"]) == {"recommendations": 1, "roadmaps": 1}

    # can't delete the last admin; the Users page with the delete section renders
    with pytest.raises(ValueError):
        db.delete_user(admin["id"])
    staff = sign_in("root@example.com")
    staff.switch_page("app_pages/admin.py").run()
    ok(staff)
    assert any(b.key == "delete_open" for b in staff.button)

    # delete the student (history kept anonymised by default)
    db.delete_user(stu["id"])
    assert db.get_user(stu["id"]) is None and db.list_roadmaps(stu["id"]) == [] and db.get_progress(rid) == {}
    sub = db.get_all_submissions()[0]
    assert sub["id"] == res["submission_id"] and sub["user_id"] is None   # kept for stats / training

    # the deleted student, still signed in, is signed out on their next click
    at.run()
    ok(at)
    assert "user" not in at.session_state and any("removed by an administrator" in w.value for w in at.warning)

    # delete a counselor with their history wiped; a role change applies immediately
    other = db.create_user("other@example.com", "Other", "password123")
    signed_in = sign_in("other@example.com")
    db.set_user_role(other["id"], "counselor")
    signed_in.run()
    assert signed_in.session_state["user"]["role"] == "counselor"
    db.delete_user(coach["id"], delete_history=True)
    assert db.get_user(coach["id"]) is None


def test_guest_and_student_signup():
    import db
    db.init_db()
    db.create_user("root@example.com", "Root", "password123", role="admin")  # no first-run form now

    at = new_app()
    button(at, "Continue as guest").click()
    at.run()
    ok(at)
    assert at.session_state["user"].get("guest")
    get_recommendation(at)
    assert button(at, "Save to My roadmaps").disabled  # guests can't save
    assert not any(str(c.key).startswith("learn::") for c in at.checkbox)  # ...so they can't track either

    at2 = new_app()
    at2.text_input(key="signup_email").set_value("stu@example.com")
    at2.text_input(key="signup_pw").set_value("password123")
    name = next(t for t in at2.text_input if t.label == "Your name")
    name.set_value("Stu Dent")
    confirm = next(t for t in at2.text_input if t.label == "Confirm password")
    confirm.set_value("password123")
    button(at2, "Create account").click()
    at2.run()
    ok(at2)
    assert at2.session_state["user"]["role"] == "student"
    labels = [p.label for p in at2.get("page_link")] if at2.get("page_link") else []
    assert "Review queue" not in labels


def test_mark_as_learned_only_in_my_roadmaps():
    import db
    db.init_db()
    db.create_user("root@example.com", "Root", "password123", role="admin")
    db.create_user("learner@example.com", "Learner", "password123")
    at = sign_in("learner@example.com")
    res = get_recommendation(at)
    first, second = res["results"][0]["role"], res["results"][1]["role"]
    uid = at.session_state["user"]["id"]

    # Career finder never shows "mark as learned" boxes, before or after saving
    assert not at.checkbox
    at.button(key="save_to_track").click()
    at.run()
    ok(at)
    rid = db.find_roadmap(uid, first)
    assert rid and not at.checkbox
    assert any(b.key == "open_my_roadmaps" for b in at.button)    # points to My roadmaps instead

    # marking happens in My roadmaps (for this career only)
    at.button(key="open_my_roadmaps").click()
    at.run()
    ok(at)
    boxes = [c for c in at.checkbox if str(c.key).startswith(f"prog_{rid}_")]
    assert boxes, "My roadmaps should list the checklist for the saved career"
    item_key = boxes[0].key[len(f"prog_{rid}_"):]
    boxes[0].check().run()
    ok(at)
    assert db.get_progress(rid) == {item_key: True}

    # back in the Career finder: progress is shown (read-only), still no checkboxes
    at.switch_page("app_pages/career_finder.py").run()
    ok(at)
    assert not at.checkbox
    # another (unsaved) career has nothing saved
    at.button(key=f"pick_{second}").click()
    at.run()
    assert db.find_roadmap(uid, second) is None and not at.checkbox
    # re-saving the same career updates that roadmap instead of creating a duplicate
    at.button(key=f"pick_{first}").click()
    at.run()
    button(at, "Save to My roadmaps").click()
    at.run()
    assert [r["role"] for r in db.list_roadmaps(uid)].count(first) == 1


def test_completing_roadmap_celebrates():
    import db
    db.init_db()
    db.create_user("root@example.com", "Root", "password123", role="admin")
    db.create_user("done@example.com", "Finisher", "password123")
    at = sign_in("done@example.com")
    res = get_recommendation(at)
    at.button(key="save_to_track").click()
    at.run()
    rid = db.find_roadmap(at.session_state["user"]["id"], res["results"][0]["role"])
    at.switch_page("app_pages/my_roadmaps.py").run()
    prefix = f"prog_{rid}_"

    saw_phase_toast = False
    for _ in range(60):  # tick every skill and milestone in My roadmaps, one per run
        remaining = [c for c in at.checkbox if str(c.key).startswith(prefix) and not c.value]
        if not remaining:
            break
        remaining[0].check().run()
        ok(at)
        saw_phase_toast |= any("Phase" in str(t.value) for t in at.toast)
    assert saw_phase_toast, "finishing a phase should show an encouraging toast"
    banners = [h.value for h in at.get("html") if "Roadmap complete" in str(getattr(h, "value", h))]
    assert banners, "finishing the whole roadmap should show the celebration banner"

    # un-ticking one item removes the banner again
    next(c for c in at.checkbox if str(c.key).startswith(prefix)).uncheck().run()
    assert not [h for h in at.get("html") if "Roadmap complete" in str(getattr(h, "value", h))]

def sign_in(email):
    at = new_app()
    next(t for t in at.text_input if t.label == "Email").set_value(email)
    next(t for t in at.text_input if t.label == "Password").set_value("password123")
    button(at, "Sign in").click()
    at.run()
    ok(at)
    return at


def test_counselor_review_reaches_the_student():
    import db
    db.init_db()
    db.create_user("root@example.com", "Root", "password123", role="admin")
    db.create_user("coach@example.com", "Ravi Kumar", "password123", role="counselor")
    stu = db.create_user("stu@example.com", "Stu Dent", "password123")

    # student gets a recommendation and gives it a thumbs down
    at = sign_in("stu@example.com")
    res = get_recommendation(at)
    role, sid = res["results"][0]["role"], res["submission_id"]
    db.save_feedback(sid, stu["id"], role, res["results"][0]["career"], 0, "Data Science", "I prefer analysis")
    assert db.unseen_review_count(stu["id"]) == 0

    # counselor corrects it with a note for the student
    coach = sign_in("coach@example.com")
    coach.text_area[0].set_value("Your love of statistics fits Data Science better.")
    button(coach, "Save correction").click()
    coach.run()
    ok(coach)
    assert db.get_review(sid)["review_status"] == "corrected"
    assert db.unseen_review_count(stu["id"]) == 1          # the student has a new notification

    # student sees the review, with the counselor's name, note and Data Science roles to choose from
    at = sign_in("stu@example.com")
    at.switch_page("app_pages/counselor_feedback.py").run()
    ok(at)
    page_text = " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)
    assert "Ravi Kumar" in page_text and "statistics fits Data Science" in page_text
    assert db.unseen_review_count(stu["id"]) == 0          # opening the page marks it read
    choose = [b for b in at.button if b.label == "Choose this career"]
    assert choose, "roles in the corrected career area should be offered"
    choose[0].click()
    at.run()
    ok(at)
    import career_knowledge as ck
    chosen = at.session_state["chosen_role"]
    assert ck.ROLES_BY_NAME[chosen]["career"] == db.get_review(sid)["admin_override"]
    # the Career finder shows the counselor's review banner on that result
    at.switch_page("app_pages/career_finder.py").run()
    ok(at)
    assert any("reviewed your recommendation" in str(m.value) for m in at.markdown)

    # "recommendation is fine" also reaches the student as a confirmation
    res2 = get_recommendation(at)
    db.save_feedback(res2["submission_id"], stu["id"], res2["results"][0]["role"], res2["results"][0]["career"], 0)
    db.mark_feedback_reviewed(res2["submission_id"], "Ravi Kumar", "Looks right to me")
    assert db.unseen_review_count(stu["id"]) == 1
    at.run()
    assert any("confirmed it fits you" in str(s.value) for s in at.success)


def test_model_performance_simple_for_students_full_for_staff():
    import db
    db.init_db()
    db.create_user("root@example.com", "Root", "password123", role="admin")
    db.create_user("kid@example.com", "Kid", "password123")

    at = sign_in("kid@example.com")
    at.switch_page("app_pages/model_performance.py").run()
    ok(at)
    assert [m.label for m in at.metric] == ["Accuracy", "Precision", "Recall", "F1-score"]
    assert all(0.5 < float(m.value.rstrip("%")) / 100 <= 1 for m in at.metric)
    assert not at.tabs, "students shouldn't see the detailed evaluation tabs"

    staff = sign_in("root@example.com")
    staff.switch_page("app_pages/model_performance.py").run()
    ok(staff)
    assert staff.tabs, "admins keep the full evaluation"


def test_retrain_uses_same_test_set_without_touching_files():
    import trainer
    mtime = os.path.getmtime(os.path.join(ROOT, "rf_model.joblib"))
    result = trainer.retrain([{"skills": "machine learning, deep learning", "career": "Artificial Intelligence"}])
    assert 0.5 < result["before"] <= 1 and 0.5 < result["after"] <= 1
    assert result["extra_rows"] == 1
    assert os.path.getmtime(os.path.join(ROOT, "rf_model.joblib")) == mtime  # activate() not called


def test_pdf_and_passwords():
    import db
    from pdf_report import build_report
    import recommender as rec, core
    db.init_db()
    u = db.create_user("x@example.com", "X", "password123")
    assert db.authenticate("x@example.com", "password123")["id"] == u["id"]
    assert db.authenticate("x@example.com", "wrong-password") is None
    with pytest.raises(ValueError):
        db.create_user("x@example.com", "X", "password123")

    profile = {"education": "Graduate", "field": "Other", "experience": "Complete beginner", "skills": ["SQL"],
               "interests": ["data"], "subjects": [], "chosen_subjects": [], "priorities": [],
               "traits": {k: 3 for k in ("coding", "math", "creativity", "people", "detail")},
               "hours_per_week": 10, "timeline": "6 months", "goal": "Café analytics – ₹ budget ✔"}
    results, _ = rec.score_roles(profile, None, [])
    from genai_roadmap import generate_roadmap_offline
    rm = generate_roadmap_offline("Data Science", "SQL", profile, "Data Analyst")
    planned = rec.plan_timeline(rm["roadmap_phases"], ["SQL"], 10, "Complete beginner")
    pdf = build_report(profile, results, "Data Analyst", planned, rm, ["you enjoy data"], "Test Student")
    assert pdf[:4] == b"%PDF" and len(pdf) > 2000
