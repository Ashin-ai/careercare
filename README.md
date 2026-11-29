# CareerCare: AI-Based Career Recommendation System

**CareerCare** recommends suitable careers to a student from their skills,
interests, subjects and work style, and turns the career they choose into a
personalised learning roadmap: phases, study materials, project ideas,
interview questions and a weekly study plan.

It ships as a working Streamlit web app with three roles (Student, Counselor
and Admin), backed by a Random Forest model compared against other ML models
and trained on a real dataset.

---

## 1. What's inside

```
career-recommendation-system/
├── Career_Dataset.xlsx              # Raw dataset (Career, Skill columns)
├── career_model.py                  # Cleans data, trains & compares 3 ML models
├── train_and_save.py                # Trains + saves the final model + report plots
├── genai_roadmap.py                 # GenAI roadmap generator (LLM + offline demo mode)
├── career_knowledge.py              # Profile form options + 20 specific roles with roadmaps
├── recommender.py                   # Skill matching, model explanations, role scoring, timelines
├── visuals.py                       # Decision-tree / pipeline / roadmap diagrams + charts
├── db.py                            # SQLite: users, submissions, feedback, saved roadmaps, progress
├── auth.py                          # Sign in / sign up / guest, roles, first-admin setup
├── core.py                          # Shared cached model loading, roadmap building, settings
├── student_ui.py                    # Profile form, career choice, result tabs, save/PDF/feedback
├── mentor.py                        # AI career mentor chat (Claude, with offline answers)
├── resources.py                     # Curated study materials (courses, books, docs) per skill
├── pdf_report.py                    # Downloadable PDF career report
├── trainer.py                       # Retrain the model with feedback (admin page)
├── resume_parser.py                 # Resume upload -> skills and interests
├── evaluation.py                    # "Model performance" page
├── theme.py + .streamlit/config.toml  # Green & cream look
├── app.py                           # Entry point: sign-in + role-based navigation
├── app_pages/                       # career_finder, my_roadmaps, ai_mentor, model_performance,
│                                    # counselor (review queue), admin (users & model)
├── tests/                           # pytest + Streamlit AppTest end-to-end tests
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
│
├── model_comparison_results.csv     # Metrics for all 3 models (generated)
├── confusion_matrix.png             # Confusion matrix plot (generated)
├── feature_importance.png           # Top skills plot (generated)
├── model_comparison.png             # Accuracy/F1 bar chart (generated)
├── rf_model.joblib                  # Trained Random Forest (generated)
├── vectorizer.joblib                # Fitted TF-IDF vectorizer (generated)
├── label_encoder.joblib             # Career label encoder (generated)
├── submissions.db                   # SQLite DB of student submissions (created on first run)
│
└── AI_Career_Recommendation_Report_Updated.docx   # Full project report/abstract
```

Files marked "(generated)" are **not** in version control by default — they
are produced by running the scripts in Section 3. This README assumes you
are starting from just the source files (`.py`, `.xlsx`, `.txt`, `.md`).

---

## 2. How the system works (architecture)

```
Student profile: skills, interests, subjects, work style, priorities, goals
        │                                         │
        ▼                                         │
Skill matching to model vocabulary               │
(exact + typo-tolerant)                          │
        │                                         │
        ▼                                         │
TF-IDF vectorization  ──► (same vectorizer used at training time)
        │                                         │
        ▼                                         ▼
Random Forest classifier              Profile-fit scoring for 20
(6 broad career areas)                specific roles (career_knowledge.py)
        │                                         │
        └──────────► Blend: 55% ML + 45% profile ◄┘
                              │
                              ▼
            Ranked specific roles + "How the AI decided" visuals
                              │
                              ▼
GenAI (LLM) prompt  ──► Phased roadmap, skill gaps, project ideas,
        │                interview questions, weekly plan
        ▼
Displayed to student  +  logged to submissions.db
                              │
                              ▼
                  Admin/Counselor dashboard
                  (view submissions, override a
                   prediction, audit trail)
```

**Why Random Forest?** Three algorithms (Decision Tree, Random Forest, KNN)
were trained and compared on the same 80/20 split, and Random Forest scored
best of the three:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Decision Tree | 0.835 | 0.786 | 0.863 | 0.804 |
| **Random Forest** | **0.892** | **0.885** | **0.900** | **0.891** |
| KNN | 0.812 | 0.850 | 0.833 | 0.829 |

The in-app **Model performance** page adds 5-fold cross-validation and a
Logistic Regression baseline. There, Logistic Regression reaches about the
same accuracy (~88.5%) and a slightly higher macro F1 than the Random Forest,
so it's a reasonable alternative. The Random Forest is kept because the app's
explanations (tree votes, decision paths) are built on it.

---

## 3. Prerequisites

- **Python 3.9+** (tested on 3.11)
- **pip**
- Internet access only if you enable *live* GenAI roadmap generation (an
  offline demo mode works with zero setup — see Section 6)

Check your Python version:
```bash
python3 --version
```

---

## 4. Build it from scratch — step by step

### Step 1: Get the project files in one folder
Place `Career_Dataset.xlsx`, all `.py` files, and `requirements.txt` in the
same folder (e.g. `career-recommendation-system/`), then `cd` into it.

### Step 2: Create a virtual environment (recommended)
```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Explore & compare the models (optional but recommended)
This cleans the dataset, trains all three models, and prints full metrics —
useful for your report and to sanity-check the data:
```bash
python career_model.py
```
Expected: prints dataset shape before/after deduplication, class
distribution, and a classification report + comparison table for Decision
Tree, Random Forest, and KNN. Also writes `model_comparison_results.csv`.

### Step 5: Train and save the production model
This step is **required** before running the app — it produces the
`.joblib` files the app loads, plus the report plots:
```bash
python train_and_save.py
```
Expected output:
```
Saved confusion_matrix.png
Saved feature_importance.png
Saved rf_model.joblib, vectorizer.joblib, label_encoder.joblib
Final test accuracy: 0.892...
```

### Step 6: Launch the web app
```bash
streamlit run app.py
```
This opens the app in your browser at `http://localhost:8501`. A
`submissions.db` SQLite file is created automatically on first use — no
manual database setup needed.

**That's the whole build.** Steps 4–6 can be re-run any time the dataset
changes; Step 6 always picks up whatever `.joblib` files exist from the
last Step 5 run.

---

## 5. Using the app

### First launch
The first time the app runs, it asks you to **create the admin account**
(or set `ADMIN_EMAIL` and `ADMIN_PASSWORD`, and it's created automatically).
There is no default password.

### Accounts and roles
| Role | Gets |
|---|---|
| **Guest** | Everything for students, but nothing is saved |
| **Student** (self sign-up) | Career finder, My roadmaps (saved, with progress), AI mentor, Model performance |
| **Counselor** (created by an admin) | + Review queue |
| **Admin** | + Users & model (manage roles, retrain the model) |

Passwords are stored as salted PBKDF2 hashes in `submissions.db`, never in plain text.

### Student
1. Sign in, create a student account, or continue as a guest.
2. Optionally **upload a resume** (PDF, Word or text): your skills and
   interests are filled in automatically. Check them before submitting.
3. Fill in the profile form:
   - **About you:** education level, field of study, experience so far
   - **Skills:** pick from the list (these match the model's training data),
     plus any other skills as comma-separated text
   - **Interests & subjects:** what you enjoy doing and your favourite subjects
   - **Work style:** 1–5 sliders for coding, maths, creativity, working with
     people and attention to detail, plus up to 3 career priorities
   - **Goals & time:** study hours per week and a target timeline
4. Click **Get my career recommendation**. You'll see each step as it runs
   (skill matching, TF-IDF, tree votes, role scoring, roadmaps).
5. **Choose your career** from your top 5 matches, or browse the other 15.
   Everything below follows the career you choose:
   - **Roadmap:** phase flowchart (skills you already have are ticked),
     timeline against your target, readiness per phase, a 7-day plan, and
     **study materials**: for every skill still to learn, up to 3 hand-picked
     courses, books, official docs or practice sites (most free, paid ones
     marked). The same links appear in My roadmaps, the PDF report and the AI
     mentor. Links come from `resources.py`, never from the LLM, so they're real.
   - **Projects & interview prep:** project ideas and practice questions
   - **Why these careers:** why it fits, score breakdown, work-style comparison
   - **How the AI decided:** pipeline, TF-IDF weights, all 200 tree votes,
     skill influence, a single tree's decision path, and a simplified tree
6. Use the action bar: **Save to My roadmaps**, **Download PDF report**, or
   **Ask the AI mentor**. Rate the recommendation 👍 or 👎; a 👎 goes to a
   counselor.
7. In **My roadmaps**, tick off skills and milestones to track your progress %.

### Counselor
The **Review queue** lists recommendations students gave a 👎, with their
comment and suggested career. Save a correction (signed with your account
name) or mark the recommendation as fine. The model's original prediction
is always kept next to the correction for audit.

### Admin
**Users & model** lets you create counselor and admin accounts and change
roles; the app won't let you remove the last admin. The **Model & feedback**
tab shows the new training examples (counselor corrections and 👍 ratings),
and **Retrain the model with feedback** does the following:
- adds them to the training data only
- tests on the same held-out test set as before
- activates the new model only if it is at least as accurate
- backs up the old model files to `model_backups/`

Every run is logged.

---

## 6. Live AI: the mentor chat and GenAI roadmaps

Without an API key, everything still works offline:
- **Roadmaps** come from the curated role catalogue in `career_knowledge.py`.
- **The AI mentor** answers common questions (what to learn first, maths, time,
  projects, interviews, internships, comparing careers) from the same data.

**Free local AI with Ollama (recommended, no API key).** The mentor can use
an open-source model running on your own computer. It's free and private:
student data never leaves the device. It also works without internet.

1. Install Ollama from https://ollama.com/download, or on Windows run
   `winget install Ollama.Ollama`. It runs in the background after install.
2. Download a model once (about 2–5 GB):
   ```powershell
   ollama pull llama3.2:3b    # fast; fits a 4 GB GPU
   ollama pull qwen2.5:7b     # better answers, a bit slower
   ```
3. Restart the app. The AI mentor shows "Local AI mode" and uses the best
   installed model (`qwen2.5:7b` › `llama3.1:8b` › `gemma3:4b` ›
   `llama3.2:3b` › `qwen2.5:3b`). To force one, set `OLLAMA_MODEL`.

Order used by the mentor: Claude (if `ANTHROPIC_API_KEY` is set) → local
Ollama model → offline answers.

To turn on live AI with Anthropic Claude (paid, best quality):

1. Get an API key at https://console.anthropic.com.
2. Set it before starting the app (Windows PowerShell):
   ```powershell
   $env:ANTHROPIC_API_KEY = "sk-ant-..."
   $env:USE_LIVE_GENAI = "1"     # optional: also generate roadmaps with the LLM
   python -m streamlit run app.py
   ```
   Or put the same keys in `.streamlit/secrets.toml` (never commit that file).

The mentor then streams answers from Claude, using the student's profile,
chosen career and roadmap as context. It uses server-side refusal fallbacks,
so a rare safety decline is retried on another model instead of failing. If a
call fails (bad key, no internet), the mentor falls back to offline answers
and roadmaps fall back to the catalogue, with a warning.

---

## 7. Configuration

All settings are optional. Set them as environment variables or in
`.streamlit/secrets.toml`.

| Setting | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | Live AI mentor (and live roadmaps with `USE_LIVE_GENAI`) |
| `USE_LIVE_GENAI` | unset | `1` = generate roadmaps with the LLM |
| `CLAUDE_MODEL` | `claude-opus-5` | Model used by the AI mentor |
| `OLLAMA_URL` | `http://localhost:11434` | Where the local Ollama server runs |
| `OLLAMA_MODEL` | best installed | Force a specific local model, e.g. `llama3.2:3b` |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | unset | Create the first admin automatically (recommended when deploying; otherwise the app asks on first launch) |
| `CAREER_DB_PATH` | `submissions.db` | Database file |

---

## 8. Retraining with new data

If you add more rows to `Career_Dataset.xlsx` (same two-column format:
`Career`, `Skill`):

```bash
python career_model.py       # re-check the comparison metrics
python train_and_save.py     # retrain & overwrite the .joblib files + plots
```

Restart the Streamlit app afterwards so it picks up the new model
(`@st.cache_resource` caches the old one otherwise — restarting the process
clears this cache).

To retrain with **feedback from real use** instead, use **Users & model →
Model & feedback → Retrain the model with feedback** in the app. It reloads
the model automatically, with no restart needed.

### Running the tests
```powershell
python -m pytest -q
```
The end-to-end tests use a temporary database, so they never touch
`submissions.db` or the model files.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` on `streamlit run app.py` | Run `pip install -r requirements.txt` again; make sure your virtual environment is activated |
| App shows "file not found: rf_model.joblib" | You skipped Step 5 — run `python train_and_save.py` first |
| Forgot the admin password | Another admin can reset your role, or create a new admin by setting `ADMIN_EMAIL`/`ADMIN_PASSWORD` with a new email and a fresh `CAREER_DB_PATH`. There is no default password. |
| AI mentor says "Offline mode" after adding a key | Set `ANTHROPIC_API_KEY` in the same terminal before `python -m streamlit run app.py`, then restart the app |
| GenAI roadmap always shows the catalogue plan | Also set `USE_LIVE_GENAI=1` |
| Changes don't show up / strange import errors | Stop the app (Ctrl+C) and start it again. Streamlit doesn't always reload changed modules. |
| `No module named numpy._core._multiarray_umath` | The venv has libraries built for a different Python version. Delete `venv`, recreate it, and reinstall with `python -m pip install -r requirements.txt` |
| `openpyxl` error reading the xlsx file | Run `pip install openpyxl --upgrade` |

---

## 10. Known limitations & future work

- The "User Experience (UX) and UI Design" career has the fewest training
  samples (57 after deduplication) — predictions for this class are less
  reliable than for the other five.
- The dataset's skill text is free-form and contains typos/inconsistent
  phrasing; TF-IDF handles this reasonably well, but a controlled skill
  taxonomy or spell-correction step would improve feature quality further.
- Planned extensions: skill-gap analysis against real job postings,
  job-market insights (demand, salary ranges), Google sign-in, and email
  reminders for the weekly plan.

---

## 11. Results summary (for quick reference)

- **Dataset:** 4,076 raw rows → 2,176 after deduplication, 6 career classes
- **Best model:** Random Forest — 89.2% accuracy, 0.891 macro F1-score
- **Feature engineering:** TF-IDF on normalized, comma-separated skill text
- **Full report:** see `AI_Career_Recommendation_Report_Updated.docx` for
  the complete write-up, dataset analysis, and evaluation plots
