# Build prompt — AI Career Recommendation System

Copy everything below the line into your AI coding assistant, in an empty project folder that
contains only `Career_Dataset.xlsx`.

---

Build a complete, working AI career recommendation website in Python with Streamlit. The
project folder already contains `Career_Dataset.xlsx`. Work through the phases below in order,
run and test each phase before moving on, and do not stop until every item in the
"Definition of done" section passes. If anything in this prompt conflicts with what you find in
the data, tell me and choose the option that keeps the app working.

## 0. Environment and constraints

- Python 3.10+. Create a virtual environment and a `requirements.txt` with pinned versions:
  pandas, numpy, scikit-learn, matplotlib, joblib, streamlit (>= 1.51), altair (>= 5),
  openpyxl, anthropic. Do not add graphviz or plotly: Streamlit renders Graphviz DOT strings in
  the browser, and Altair ships with Streamlit.
- Everything must run offline with no API key. Live GenAI output is an optional switch.
- Train the model with the same scikit-learn version the app runs with, so the saved `.joblib`
  files load without version warnings.
- Keep the code in these files: `train_model.py`, `career_knowledge.py`, `recommender.py`,
  `visuals.py`, `genai_roadmap.py`, `db.py`, `theme.py`, `app.py`, `.streamlit/config.toml`,
  `tests/`, `README.md`.

## 1. Data and model (`train_model.py`)

`Career_Dataset.xlsx` has two columns: `Career` (label) and `Skill` (a messy, comma-separated
free-text list of skills with typos and inconsistent spacing and case). There are 6 careers:
Artificial Intelligence, Data Science, Development, Security, Software Development and
Engineering, and User Experience (UX) and User Interface (UI) Design.

1. Load the file, drop exact duplicate rows, and drop rows with empty `Skill`.
2. Normalise each skill list: split on commas, strip whitespace from every item, lowercase,
   drop empty items. Each skill phrase must become **one token with no leading or trailing
   spaces**. Use a TF-IDF vectorizer with a custom tokenizer that does this split, with
   `lowercase=True`, `min_df=2` and `token_pattern=None`. (A regex token pattern like `[^,]+`
   keeps leading spaces and creates duplicate features such as `"python"` and `" python"`; do
   not do that.)
3. Label-encode `Career`. Split the data 80/20, stratified, `random_state=42`.
4. Train and compare a Decision Tree, a Random Forest (200 trees, `class_weight="balanced"`) and
   KNN (k=7). Print accuracy and macro precision, recall and F1, and save
   `model_comparison_results.csv`.
5. Keep the best model by macro F1 (expected: Random Forest, around 0.89 accuracy). Save
   `rf_model.joblib`, `vectorizer.joblib`, `label_encoder.joblib`, `confusion_matrix.png`, and
   `feature_importance.png` (top 15 skills).
6. Also train and save `surrogate_tree.joblib`: a `DecisionTreeClassifier(max_depth=4,
   min_samples_leaf=15)` fitted on the whole dataset to predict **the Random Forest's own
   predictions**. Print its fidelity (how often it agrees with the forest) and its accuracy.
   Save both numbers in `surrogate_metrics.json`.

## 2. Knowledge base (`career_knowledge.py`)

The model only knows 6 broad areas. This file lets the app recommend specific roles.

- `CAREER_CLASSES` in LabelEncoder order.
- `CLASS_COLORS`: a fixed, colour-blind-safe colour per class, used for identity in every
  chart: `#2a78d6`, `#eb6834`, `#1baf7a`, `#eda100`, `#e87ba4`, `#008300`.
- `CLASS_SHORT`: short display names (AI, Data Science, Development, Security, Software Eng.,
  UX/UI Design).
- Profile form options:
  - `SKILL_GROUPS`: about 55 skills in groups (Programming & web, Data & AI, Infrastructure &
    security, Testing & quality, Design & media, Soft skills). Use the dataset's own most
    frequent spellings so the model recognises them. Include Python, Java, JavaScript, C/C++, R,
    SQL, HTML and CSS even if they are not in the model vocabulary.
  - `INTERESTS`: 16 keyed interests, e.g. `web_apps`, `data`, `ai`, `language`, `vision`,
    `security`, `design`, `games`, `hardware`, `algorithms`, `research`, `infra`, `quality`,
    `people`, `fintech`, `storytelling`, each with a friendly label.
  - `SUBJECTS`: 9 school or university subjects.
  - `EDUCATION_LEVELS`.
  - `FIELDS_OF_STUDY`: each field maps to the subjects it implies.
  - `EXPERIENCE_LEVELS`: each maps to a roadmap time multiplier: beginner 1.25, coursework
    1.0, projects 0.85, internship 0.7.
  - `TRAITS`: coding, math, creativity, people, detail, each rated 1–5, with low and high
    labels.
  - `PRIORITIES`: 7 items, e.g. High salary, Job stability, Creative freedom, Social impact,
    Remote-friendly work, Research & innovation, Fast entry into a job.
  - `TIMELINES`: 3, 6, 9, 12 and 18+ months, mapped to weeks.
- `ROLES`: 20 specific roles, each with `name`, `career` (one of the 6 classes), `summary`,
  `interests`, `subjects`, `traits` (1–5 each), `priorities`, `match` (lowercase skill terms),
  5 roadmap `phases` (each with `title`, `weeks` at about 10 h/week, 2–4 `skills` and a concrete
  `milestone`), 3 `projects` and 5 `interview` questions. Use these roles:
  - AI: Machine Learning Engineer; NLP / Generative AI Engineer; Computer Vision & Robotics
    Engineer.
  - Data Science: Data Analyst; Data Scientist; Data Engineer.
  - Development: Frontend / Full-Stack Web Developer; Mobile App Developer; Game Developer;
    Blockchain Developer.
  - Security: SOC / Security Analyst; Penetration Tester (Ethical Hacker); Cloud & Network
    Security Engineer.
  - Software Development and Engineering: Software Engineer (Backend); QA / Test Automation
    Engineer; DevOps / Cloud Engineer; Embedded & IoT Engineer.
  - UX/UI Design: UI / Visual Designer; UX Researcher; Product Designer (UX/UI).
  Write realistic, specific content for every role. No placeholders.

## 3. Recommendation engine (`recommender.py`)

1. `match_skills(skills, vectorizer)`: map each student skill to a vocabulary token by exact
   match first, then fuzzy match (`difflib`, cutoff 0.84) to catch typos like
   "machne lerning". Return the model input and one record per skill:
   `{input, token, how: exact|fuzzy|none}`.
2. `predict()`: return TF-IDF vector and class probabilities, or `None` if no skill was
   recognised.
3. `explain()`:
   - TF-IDF weight of each recognised skill.
   - The vote of every one of the 200 trees, plus vote counts.
   - Leave-one-out influence: re-run the model without each skill (one batched
     `predict_proba` call) and record how much the top class's probability changes.
4. `default_tree_index()`: the shortest-path tree that agrees with the forest.
   `tree_path(estimator, X)`: the ordered root-to-leaf decisions, with feature, threshold,
   the student's value, direction taken, and majority class and purity at each node.
5. `surrogate_path()`: the student's path through the surrogate tree.
6. `score_roles(profile, ml_probs)`:
   - For each role:
     `score = 0.55 × ML + 0.45 × fit`.
   - ML is the forest's probability for the role's career area, divided by the top class's
     probability, so the top area counts as 1.
   - `fit = 0.30 interests + 0.30 work style + 0.15 subjects + 0.15 skill overlap
     + 0.10 priorities`.
   - Work style is `1 − mean(|you − role|) / 4`. The other parts are 0–1 overlap scores.
   - If no skill was recognised, use `fit` alone.
   - Return every part so the UI can show a breakdown.
7. `has_skill(phase_skill, user_skills)`: word-boundary match in either direction, or
   `SequenceMatcher` ratio above 0.85. A one-letter skill like "R" must not match every phrase.
8. `plan_timeline(phases, user_skills, hours_per_week, experience)`: scale each phase by
   `clamp(10/hours, 0.35, 2.5) × experience multiplier × (1 − 0.5 × share of phase skills
   already known)`, round to 0.5 weeks with a minimum of 1, and return start and end weeks
   plus each skill's have/learn status.

## 4. GenAI roadmap (`genai_roadmap.py`)

- `generate_roadmap(career, skills, profile, role)` calls Claude with the official `anthropic`
  Python SDK. Use model `claude-opus-5`, overridable with the `CLAUDE_MODEL` environment
  variable, and `max_tokens` of about 16000.
  - The prompt includes the full profile and asks for JSON only, with these keys:
    `skill_gaps`, `roadmap_phases` (`[{title, weeks, skills, milestone}]`),
    `learning_roadmap`, `project_ideas`, `interview_questions` and `weekly_plan` (7 days
    fitting the student's weekly hours).
  - Strip code fences before parsing. Validate the shape. On any failure, fall back to the
    offline version and tell the user why.
- `generate_roadmap_offline(...)` builds the same structure from the role catalogue:
  - `skill_gaps`: phase skills the student doesn't have yet.
  - A weekly plan built around the first phase that still has skills to learn, with hours per
    day that add up to the student's weekly budget.
- The app uses offline mode unless `USE_LIVE_GENAI=1` and `ANTHROPIC_API_KEY` are both set.
  Cache results per (role, profile) with `st.cache_data`.

## 5. Storage (`db.py`)

SQLite `submissions.db`, created automatically. Table `submissions` has these columns:

- `id`, `timestamp`, `skills_input`, `predicted_career`, `confidence`, `alternatives`
- `recommended_role`, `profile_json`
- `admin_override`, `override_note`, `reviewed_by`

Provide:

- `init_db()`, which also adds any missing columns to an older database.
- `log_submission()`, `get_all_submissions()`, `apply_override()` and
  `get_submission_stats()`.

An override never changes the original prediction; it is stored next to it for audit.

## 6. Visualisations (`visuals.py`)

Altair charts for `st.altair_chart(width="stretch")`, and Graphviz DOT strings for
`st.graphviz_chart`. Graphviz renders in the browser; do not install the graphviz package.

**Important:** give every chart with a discrete y axis a height of `alt.Step(n)`, never a
fixed pixel height. Streamlit 1.51 squashes fixed-height bar charts into a single row.

Charts:

1. **Pipeline diagram:** skills → cleaning and matching → TF-IDF → Random Forest vote →
   blend ← profile-fit scoring ← profile; blend → top role → roadmap. Label each step with the
   student's real numbers.
2. **TF-IDF weights:** horizontal bars.
3. **Forest vote grid:** a waffle of 200 squares (25 per row), coloured by the career each tree
   voted for, grouped by class.
4. **Class probabilities:** bars with percentage labels.
5. **Skill influence:** diverging bars, green for skills that push toward the career and red
   for skills that pull away. Set the colour domain explicitly so the colours can't swap.
6. **Single tree path:** "Has 'skill'?" boxes coloured by the leaning class. Show dashed stubs
   for the branches not taken and a leaf box with the vote. If the path is longer than 22
   questions, show the first and last 11 with a "… N more questions …" node between them.
7. **Surrogate tree:** the whole 4-level tree, with the student's path in bold and the leaf
   marked "★ YOU ★". Show fidelity and accuracy beside it.
8. **Role score breakdown:** stacked horizontal bars for the top 6 roles, one segment per score
   part, sorted best first using an explicit list, with the total at the end of each bar.
9. **Work-style comparison:** a dumbbell (dot) chart with "You" and the role on each trait,
   scale 1–5.
10. **Roadmap flowchart:** HTML-label nodes. A "You today" box lists the student's skills. Each
    phase lists its skills, with ✔ for skills they have (greyed) and ○ for skills to learn. A
    milestone note sits beside each phase, and the chain ends at "Job-ready: role ≈ N weeks".
11. **Timeline Gantt:** phase bars in weeks, with a dashed red line at the student's target.
12. **Phase coverage:** stacked bars of skills already had versus to learn in each phase.

Use theme green `#2F7A55` for single-series charts. Keep the career colours only where careers
are compared.

## 7. Look and feel (`.streamlit/config.toml` and `theme.py`) — green and cream

- `config.toml`:
  - `base = "light"`, primary `#2F7A55`, background `#FBF7EE`, secondary background
    `#F4EDDC`, text `#1E2B26`, borders `#E6DCC3`.
  - Fonts: Inter for body text and Plus Jakarta Sans for headings, both via Google Fonts URLs.
  - Medium corner radius.
  - `[theme.sidebar]`: background `#1F4D3A`, text `#FBF7EE`, primary `#9CC5A9`.
- `theme.py`: injects a small CSS block and provides these helpers:
  - `hero(title, subtitle, pill)`: a green gradient banner with a small SVG path-and-flag
    illustration.
  - `section(num, title, subtitle)`: a numbered green-circle heading for the form sections.
  - `cards(items)`: summary cards that wrap long text. The first card is a green gradient.
    Use these instead of `st.metric`, which truncates long role names.
  - `pills(items)`: green skill chips.
  - `sidebar_brand()`: logo and app name.
- CSS extras:
  - The form as a white rounded card.
  - Tabs as pills on a cream bar.
  - Graphviz diagrams on cream cards.
  - A centred muted footer.
- Only use stable Streamlit selectors (`data-testid`, `data-baseweb`).

## 8. The app (`app.py`) — wide layout, two roles chosen in the sidebar

**Student view**

1. Hero banner, then one `st.form` with five numbered sections:
   1. **About you:** education, field of study, experience.
   2. **Skills:** a multiselect from `SKILL_GROUPS`, plus a free-text "other skills" box.
   3. **Interests & subjects:** multi-select `st.pills`.
   4. **Work style:** five 1–5 sliders, plus up to 3 priority pills.
   5. **Goals & time:** hours per week (2–40), a target timeline select-slider, and an optional
      goal text box.
2. On submit, require at least one skill or interest. Run the pipeline inside
   `st.status("Preparing your career recommendation…")`, writing each step as it happens with a
   short pause between steps: profile read → skills matched (N recognised, N typo-corrected) →
   TF-IDF vector → "X of 200 trees voted for Y" → 20 roles scored → roadmap built. Save the
   result in `st.session_state` so widgets don't lose it on rerun, and log the submission.
3. Results: three summary cards (best-fit role, ML-predicted area with its confidence, overall
   match score), then four tabs:
   - **Career matches:**
     - The top role with a "Why this fits you" sentence built from the matching interests,
       skills, subjects, work style and ML probability.
     - The score breakdown chart and the work-style chart.
     - Expanders for the next 4 roles.
     - A full score table in an expander.
   - **How the AI decided:** steps 1–7 in this order:
     - Pipeline diagram.
     - Skill-matching table.
     - TF-IDF chart.
     - Forest vote grid and probability chart.
     - Skill influence.
     - Single-tree explorer in an `@st.fragment`, with a number input (0–199) defaulting to the
       shortest agreeing tree.
     - Surrogate tree with its metrics.
     - The blend formula as `st.latex`, with a plain-language caption for every chart.
   - **Visual roadmap:**
     - A selector to switch between the top 5 roles.
     - Cards for estimated weeks (with the target), study pace, skills covered and number of
       phases.
     - A readiness progress bar.
     - A warning with the hours per week needed if the plan misses the target, otherwise a
       success message.
     - The flowchart, Gantt and coverage charts, the skill-gap pills, and a 7-column weekly
       plan in bordered cards.
   - **Projects & interview prep:** project ideas, a text summary of the roadmap, and numbered
     interview questions.

**Admin / Counselor view**

- The password comes from the `ADMIN_PASSWORD` environment variable. If it's not set, show a
  clear warning and accept `admin123` for local use only.
- Stats cards, then a submissions table with the recommended role.
- A select box to review one submission, with its full profile in an expander.
- An override form (career, reason, reviewer name required) that keeps the original
  prediction.

## 9. Tests and verification

- `tests/test_pipeline.py` (pytest). Assert that:
  - Class order matches `CAREER_CLASSES`.
  - Every skill in `SKILL_GROUPS` except programming languages is recognised by the vocabulary.
  - "machne lerning" fuzzy-matches "machine learning".
  - An ML-heavy profile ranks an AI role first.
  - A design-heavy profile ranks a UX role first.
  - A profile with no known skills still returns ranked roles.
  - `plan_timeline` shortens phases whose skills the student already has.
  - Every DOT builder and chart builds without errors.
- `tests/test_app.py` uses `streamlit.testing.v1.AppTest`:
  - Add the project root to `sys.path` first.
  - Point the database at a temporary file, so tests never touch the real `submissions.db`.
  - Fill the form, submit, and assert there are no exceptions and 4 tabs.
  - Change the tree number and the roadmap role, and assert there are still no exceptions.
  - Log in as admin and assert the submissions table renders.
  - Avoid `format_func` on select boxes, because AppTest can't set values through it; use
    display strings as the options instead.
- Run `python train_model.py`, `pytest`, and `streamlit run app.py`. Then open the app, submit
  a real profile, and check that every chart has readable, unsquashed bars and that no text is
  cut off.

## 10. README.md

Setup, training, running, how the algorithm and blend work (including the surrogate tree's
limits), turning on live GenAI, changing the admin password, the project structure, and
troubleshooting. Include one troubleshooting item on restarting Streamlit after changing
imported modules or `config.toml`.

## Definition of done

- [ ] `python train_model.py` finishes and prints the model comparison and surrogate fidelity.
- [ ] `pytest` passes.
- [ ] `streamlit run app.py` opens a green-and-cream site with no errors or version warnings.
- [ ] A submitted profile shows all 4 tabs with every chart and diagram rendered correctly.
- [ ] The roadmap changes when hours per week, experience or known skills change.
- [ ] Admin login, the submissions table and overrides work; overrides keep the original
      prediction.
- [ ] The app works fully offline; live GenAI works when turned on and falls back cleanly when
      it fails.

When finished, give me a short summary: what you built, the test results, the model's accuracy,
the surrogate tree's fidelity, and anything you couldn't verify.
