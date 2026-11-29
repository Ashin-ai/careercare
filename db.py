"""
SQLite storage for the Career Recommendation System.

Tables
  users           accounts with a role: student, counselor or admin
  submissions     every recommendation (skills, model prediction, chosen role,
                  profile) + counselor overrides, kept side by side for audit
  feedback        thumbs up/down from students; thumbs down goes to the
                  counselor review queue
  roadmaps        roadmaps a student saved to "My roadmaps"
  progress        which roadmap skills / milestones the student has ticked off
  model_versions  history of retraining runs from the admin page

Passwords are stored as salted PBKDF2-SHA256 hashes, never in plain text.
Set CAREER_DB_PATH to use a different database file (tests do this).
"""

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_PATH = os.environ.get("CAREER_DB_PATH", "submissions.db")
ROLES = ("student", "counselor", "admin")
PBKDF2_ROUNDS = 240_000

# Columns added after the first release; init_db() adds them to older databases
EXTRA_COLUMNS = {
    "submissions": {"recommended_role": "TEXT", "profile_json": "TEXT", "user_id": "INTEGER",
                    "chosen_role": "TEXT", "is_preview": "INTEGER NOT NULL DEFAULT 0",
                    # counselor review shown back to the student
                    "review_status": "TEXT", "reviewed_at": "TEXT", "review_seen": "INTEGER NOT NULL DEFAULT 0"},
}


def _now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _connect():
    """Open a connection, commit on success (roll back on error) and always close it."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                skills_input TEXT NOT NULL,
                predicted_career TEXT NOT NULL,
                confidence REAL NOT NULL,
                alternatives TEXT,
                admin_override TEXT,
                override_note TEXT,
                reviewed_by TEXT
            );
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'student',
                pw_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                submission_id INTEGER,
                user_id INTEGER,
                role TEXT NOT NULL,
                career TEXT NOT NULL,
                rating INTEGER NOT NULL,          -- 1 = thumbs up, 0 = thumbs down
                suggested_career TEXT,
                comment TEXT,
                reviewed INTEGER NOT NULL DEFAULT 0,
                created TEXT NOT NULL,
                UNIQUE (submission_id, role)
            );
            CREATE TABLE IF NOT EXISTS roadmaps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                submission_id INTEGER,
                role TEXT NOT NULL,
                career TEXT NOT NULL,
                data_json TEXT NOT NULL,          -- everything needed to redraw / export it
                created TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS progress (
                roadmap_id INTEGER NOT NULL,
                item_key TEXT NOT NULL,
                done INTEGER NOT NULL DEFAULT 0,
                updated TEXT NOT NULL,
                PRIMARY KEY (roadmap_id, item_key),
                FOREIGN KEY (roadmap_id) REFERENCES roadmaps(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created TEXT NOT NULL,
                accuracy_before REAL,
                accuracy_after REAL,
                extra_rows INTEGER,
                activated INTEGER NOT NULL,
                run_by TEXT,
                note TEXT
            );
            """
        )
        for table, columns in EXTRA_COLUMNS.items():
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for column, col_type in columns.items():
                if column not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


# =================================================================
# Users & authentication
# =================================================================
def _hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS).hex()


def create_user(email, name, password, role="student"):
    """Returns the new user dict. Raises ValueError for bad input or a duplicate email."""
    email = email.strip().lower()
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    if "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    if not name.strip():
        raise ValueError("Please enter your name.")
    salt = secrets.token_hex(16)
    try:
        with _connect() as conn:
            cur = conn.execute(
                "INSERT INTO users (email, name, role, pw_hash, salt, created) VALUES (?, ?, ?, ?, ?, ?)",
                (email, name.strip(), role, _hash_password(password, salt), salt, _now()),
            )
            new_id = cur.lastrowid
    except sqlite3.IntegrityError:
        raise ValueError("An account with that email already exists.")
    return get_user(new_id)


def authenticate(email, password):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if row and hmac.compare_digest(row["pw_hash"], _hash_password(password, row["salt"])):
        return _public_user(row)
    return None


def _public_user(row):
    return {"id": row["id"], "email": row["email"], "name": row["name"], "role": row["role"],
            "created": row["created"]}


def get_user(user_id):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _public_user(row) if row else None


def list_users():
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY created").fetchall()
    return [_public_user(r) for r in rows]


def count_users(role=None):
    with _connect() as conn:
        if role:
            return conn.execute("SELECT COUNT(*) FROM users WHERE role = ?", (role,)).fetchone()[0]
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def set_user_role(user_id, role):
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    with _connect() as conn:
        if role != "admin":
            current = conn.execute("SELECT role FROM users WHERE id = ?", (user_id,)).fetchone()
            admins = conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]
            if current and current["role"] == "admin" and admins <= 1:
                raise ValueError("You can't remove the last admin.")
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))


def delete_user(user_id, delete_history=False):
    """
    Delete an account. Their saved roadmaps and progress always go. Their recommendations are kept
    anonymised (for statistics and model training) unless delete_history=True, which removes them
    and their feedback too. The last admin can't be deleted.
    """
    with _connect() as conn:
        row = conn.execute("SELECT role FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            raise ValueError("That account no longer exists.")
        if row["role"] == "admin" and conn.execute(
                "SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0] <= 1:
            raise ValueError("You can't delete the last admin.")
        if delete_history:
            conn.execute("DELETE FROM feedback WHERE user_id = ? OR submission_id IN "
                         "(SELECT id FROM submissions WHERE user_id = ?)", (user_id, user_id))
            conn.execute("DELETE FROM submissions WHERE user_id = ?", (user_id,))
        else:
            conn.execute("UPDATE submissions SET user_id = NULL WHERE user_id = ?", (user_id,))
            conn.execute("UPDATE feedback SET user_id = NULL WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM progress WHERE roadmap_id IN (SELECT id FROM roadmaps WHERE user_id = ?)",
                     (user_id,))
        conn.execute("DELETE FROM roadmaps WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


def user_activity(user_id):
    """What deleting this account would affect."""
    with _connect() as conn:
        one = lambda sql: conn.execute(sql, (user_id,)).fetchone()[0]
        return {"recommendations": one("SELECT COUNT(*) FROM submissions WHERE user_id = ?"),
                "roadmaps": one("SELECT COUNT(*) FROM roadmaps WHERE user_id = ?")}


# =================================================================
# Submissions
# =================================================================
def log_submission(skills_input, predicted_career, confidence, alternatives,
                   recommended_role=None, profile=None, user_id=None, preview=False):
    """Called automatically whenever a student gets a recommendation. Returns the submission id.
    preview=True marks an admin trying the student pages: kept out of stats, the review queue and retraining."""
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO submissions
                (timestamp, skills_input, predicted_career, confidence, alternatives,
                 recommended_role, profile_json, user_id, chosen_role, is_preview)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (_now(), skills_input, predicted_career, float(confidence), ", ".join(alternatives),
             recommended_role, json.dumps(profile) if profile else None, user_id, None, int(preview)),
        )
        return cur.lastrowid


def set_chosen_role(submission_id, role):
    with _connect() as conn:
        conn.execute("UPDATE submissions SET chosen_role = ? WHERE id = ?", (role, submission_id))


def get_all_submissions(include_preview=False):
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT s.*, u.name AS student_name, u.email AS student_email,
                   f.rating AS feedback_rating, f.suggested_career, f.comment AS feedback_comment,
                   f.reviewed AS feedback_reviewed, f.id AS feedback_id
            FROM submissions s
            LEFT JOIN users u ON u.id = s.user_id
            LEFT JOIN feedback f ON f.id = (
                SELECT id FROM feedback WHERE submission_id = s.id ORDER BY created DESC LIMIT 1)
            WHERE ? OR s.is_preview = 0
            ORDER BY s.id DESC
            """,
            (int(include_preview),),
        ).fetchall()
    return [dict(r) for r in rows]


def apply_override(submission_id, new_career, note, reviewed_by):
    """Counselor correction. The original model prediction is never changed."""
    with _connect() as conn:
        conn.execute(
            "UPDATE submissions SET admin_override = ?, override_note = ?, reviewed_by = ?, "
            "review_status = 'corrected', reviewed_at = ?, review_seen = 0 WHERE id = ?",
            (new_career, note, reviewed_by, _now(), submission_id),
        )
        conn.execute("UPDATE feedback SET reviewed = 1 WHERE submission_id = ?", (submission_id,))


def mark_feedback_reviewed(submission_id, reviewed_by=None, note=None):
    """Counselor says the recommendation is fine: the student is told it was confirmed."""
    with _connect() as conn:
        conn.execute("UPDATE feedback SET reviewed = 1 WHERE submission_id = ?", (submission_id,))
        conn.execute("UPDATE submissions SET review_status = 'confirmed', reviewed_by = ?, override_note = ?, "
                     "reviewed_at = ?, review_seen = 0 WHERE id = ?", (reviewed_by, note, _now(), submission_id))


def student_reviews(user_id):
    """The student's recommendations that a counselor has reviewed, newest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, recommended_role, chosen_role, predicted_career, admin_override, override_note, "
            "reviewed_by, review_status, reviewed_at, review_seen, profile_json FROM submissions "
            "WHERE user_id = ? AND review_status IS NOT NULL ORDER BY reviewed_at DESC", (user_id,)).fetchall()
    return [dict(r) for r in rows]


def unseen_review_count(user_id):
    with _connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM submissions WHERE user_id = ? AND review_status IS NOT NULL "
                            "AND review_seen = 0", (user_id,)).fetchone()[0]


def mark_reviews_seen(user_id):
    with _connect() as conn:
        conn.execute("UPDATE submissions SET review_seen = 1 WHERE user_id = ? AND review_status IS NOT NULL",
                     (user_id,))


def get_review(submission_id):
    """Review status of one submission (for the banner on the student's current result)."""
    with _connect() as conn:
        row = conn.execute("SELECT id, admin_override, override_note, reviewed_by, review_status, reviewed_at "
                           "FROM submissions WHERE id = ?", (submission_id,)).fetchone()
    return dict(row) if row and row["review_status"] else None


# feedback on real (non-preview) submissions only
_REAL = "JOIN submissions s ON s.id = f.submission_id WHERE s.is_preview = 0"


def get_submission_stats():
    with _connect() as conn:
        q = lambda sql: conn.execute(sql).fetchone()[0]
        return {
            "total_submissions": q("SELECT COUNT(*) FROM submissions WHERE is_preview = 0"),
            "overridden": q("SELECT COUNT(*) FROM submissions WHERE admin_override IS NOT NULL AND is_preview = 0"),
            "thumbs_up": q(f"SELECT COUNT(*) FROM feedback f {_REAL} AND f.rating = 1"),
            "thumbs_down": q(f"SELECT COUNT(*) FROM feedback f {_REAL} AND f.rating = 0"),
            "needs_review": q(f"SELECT COUNT(*) FROM feedback f {_REAL} AND f.rating = 0 AND f.reviewed = 0"),
        }


# =================================================================
# Feedback
# =================================================================
def save_feedback(submission_id, user_id, role, career, rating, suggested_career=None, comment=None):
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO feedback (submission_id, user_id, role, career, rating, suggested_career, comment, created)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (submission_id, role) DO UPDATE SET
                rating = excluded.rating, suggested_career = excluded.suggested_career,
                comment = excluded.comment, reviewed = 0, created = excluded.created
            """,
            (submission_id, user_id, role, career, int(rating), suggested_career, comment, _now()),
        )


def get_feedback(submission_id, role):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM feedback WHERE submission_id = ? AND role = ?",
                           (submission_id, role)).fetchone()
    return dict(row) if row else None


def training_examples():
    """
    Extra labelled rows for retraining:
      * counselor overrides      -> (skills, corrected career)
      * thumbs-up feedback       -> (skills, career of the role the student liked)
    Overrides win when both exist for the same submission.
    """
    with _connect() as conn:
        overrides = conn.execute(
            "SELECT id, skills_input, admin_override AS career FROM submissions "
            "WHERE admin_override IS NOT NULL AND is_preview = 0 AND skills_input NOT IN ('', '(none)')"
        ).fetchall()
        liked = conn.execute(
            "SELECT s.id, s.skills_input, f.career FROM feedback f JOIN submissions s ON s.id = f.submission_id "
            "WHERE f.rating = 1 AND s.admin_override IS NULL AND s.is_preview = 0 "
            "AND s.skills_input NOT IN ('', '(none)')"
        ).fetchall()
    rows = [{"submission_id": r["id"], "skills": r["skills_input"], "career": r["career"], "source": "override"}
            for r in overrides]
    seen = {r["submission_id"] for r in rows}
    rows += [{"submission_id": r["id"], "skills": r["skills_input"], "career": r["career"], "source": "thumbs up"}
             for r in liked if r["id"] not in seen]
    return rows


# =================================================================
# Saved roadmaps & progress
# =================================================================
def find_roadmap(user_id, role):
    """The student's saved roadmap for this career (one per career), or None."""
    with _connect() as conn:
        row = conn.execute("SELECT id FROM roadmaps WHERE user_id = ? AND role = ? ORDER BY id DESC LIMIT 1",
                           (user_id, role)).fetchone()
    return row["id"] if row else None


def save_roadmap(user_id, submission_id, role, career, data):
    """Save (or refresh) the student's roadmap for a career. Progress ticks for that career are kept."""
    with _connect() as conn:
        existing = conn.execute(
            "SELECT id FROM roadmaps WHERE user_id = ? AND role = ? ORDER BY id DESC LIMIT 1", (user_id, role),
        ).fetchone()
        if existing:
            conn.execute("UPDATE roadmaps SET data_json = ?, submission_id = ? WHERE id = ?",
                         (json.dumps(data), submission_id, existing["id"]))
            return existing["id"]
        cur = conn.execute(
            "INSERT INTO roadmaps (user_id, submission_id, role, career, data_json, created) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, submission_id, role, career, json.dumps(data), _now()),
        )
        return cur.lastrowid


def list_roadmaps(user_id):
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT r.*, COALESCE(SUM(p.done), 0) AS done_items
            FROM roadmaps r LEFT JOIN progress p ON p.roadmap_id = r.id
            WHERE r.user_id = ? GROUP BY r.id ORDER BY r.created DESC
            """,
            (user_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["data"] = json.loads(d.pop("data_json"))
        out.append(d)
    return out


def delete_roadmap(roadmap_id, user_id):
    with _connect() as conn:
        conn.execute("DELETE FROM roadmaps WHERE id = ? AND user_id = ?", (roadmap_id, user_id))


def get_progress(roadmap_id):
    with _connect() as conn:
        rows = conn.execute("SELECT item_key, done FROM progress WHERE roadmap_id = ?", (roadmap_id,)).fetchall()
    return {r["item_key"]: bool(r["done"]) for r in rows}


def set_progress(roadmap_id, item_key, done):
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO progress (roadmap_id, item_key, done, updated) VALUES (?, ?, ?, ?)
            ON CONFLICT (roadmap_id, item_key) DO UPDATE SET done = excluded.done, updated = excluded.updated
            """,
            (roadmap_id, item_key, int(done), _now()),
        )


# =================================================================
# Admin dashboard
# =================================================================
def dashboard_stats(days=30):
    """Counts for the admin dashboard. Preview (admin test) submissions are left out."""
    from datetime import timedelta
    since = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    week = (datetime.now() - timedelta(days=7)).isoformat(timespec="seconds")
    with _connect() as conn:
        one = lambda sql, *a: conn.execute(sql, a).fetchone()[0]
        rows = lambda sql, *a: [dict(r) for r in conn.execute(sql, a).fetchall()]
        return {
            "users": {r["role"]: r["n"] for r in rows("SELECT role, COUNT(*) AS n FROM users GROUP BY role")},
            "total": one("SELECT COUNT(*) FROM submissions WHERE is_preview = 0"),
            "this_week": one("SELECT COUNT(*) FROM submissions WHERE is_preview = 0 AND timestamp >= ?", week),
            "students_active": one("SELECT COUNT(DISTINCT user_id) FROM submissions "
                                   "WHERE is_preview = 0 AND user_id IS NOT NULL AND timestamp >= ?", since),
            "avg_confidence": one("SELECT AVG(confidence) FROM submissions WHERE is_preview = 0 AND confidence > 0"),
            "by_day": rows("SELECT substr(timestamp, 1, 10) AS day, COUNT(*) AS n FROM submissions "
                           "WHERE is_preview = 0 AND timestamp >= ? GROUP BY day ORDER BY day", since),
            "top_careers": rows("SELECT COALESCE(chosen_role, recommended_role) AS role, COUNT(*) AS n "
                                "FROM submissions WHERE is_preview = 0 GROUP BY 1 ORDER BY n DESC LIMIT 8"),
            "recent": rows("SELECT s.id, s.timestamp, COALESCE(u.name, 'Guest') AS student, "
                           "COALESCE(s.chosen_role, s.recommended_role) AS career, s.confidence, "
                           "(SELECT rating FROM feedback f WHERE f.submission_id = s.id "
                           " ORDER BY created DESC LIMIT 1) AS rating "
                           "FROM submissions s LEFT JOIN users u ON u.id = s.user_id "
                           "WHERE s.is_preview = 0 ORDER BY s.timestamp DESC LIMIT 8"),
        }


def student_roadmaps():
    """Every roadmap saved by a student, with how many items are ticked (for completion stats)."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT r.id, r.role, r.data_json, COALESCE(SUM(p.done), 0) AS done_items
            FROM roadmaps r JOIN users u ON u.id = r.user_id
            LEFT JOIN progress p ON p.roadmap_id = r.id
            WHERE u.role = 'student' GROUP BY r.id
            """
        ).fetchall()
    return [{"id": r["id"], "role": r["role"], "data": json.loads(r["data_json"]), "done_items": r["done_items"]}
            for r in rows]


# =================================================================
# Model versions
# =================================================================
def log_model_version(accuracy_before, accuracy_after, extra_rows, activated, run_by, note=""):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO model_versions (created, accuracy_before, accuracy_after, extra_rows, activated, run_by, note) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (_now(), accuracy_before, accuracy_after, extra_rows, int(activated), run_by, note),
        )


def list_model_versions():
    with _connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()]


if __name__ == "__main__":
    init_db()
    print("Database initialized at", DB_PATH)
