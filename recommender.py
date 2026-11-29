"""
Recommendation engine
----------------------
Wraps the trained Random Forest with everything the app shows the student:

  1. match_skills()      free-text/selected skills -> model vocabulary tokens
  2. predict()           TF-IDF vector -> Random Forest class probabilities
  3. explain()           TF-IDF weights, per-tree votes, skill influence
  4. tree_path()         the exact decision path through one of the 200 trees
  5. build_surrogate()   a shallow, readable decision tree that mimics the forest
  6. score_roles()       blends the ML output with interests / subjects /
                         work style / priorities to rank specific job roles
  7. plan_timeline()     rescales roadmap phases to the student's time budget
"""

import difflib
import re

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

import career_knowledge as ck

RANDOM_STATE = 42

# Weights of the profile-fit components (sum to 1)
FIT_WEIGHTS = {"interests": 0.30, "work_style": 0.30, "subjects": 0.15, "skills": 0.15, "priorities": 0.10}
# How much the ML prediction counts in the final blend when skills were recognised
ML_WEIGHT = 0.55


def normalize_skills(text):
    parts = [p.strip().lower() for p in str(text).split(",") if p.strip()]
    return ", ".join(parts)


def split_skills(text):
    return [p.strip() for p in str(text).split(",") if p.strip()]


# ---------------------------------------------------------------
# 1. Skill matching
# ---------------------------------------------------------------
def match_skills(skills, vectorizer):
    """
    Map each student skill onto a token the TF-IDF vectorizer knows.

    The training text is "a, b, c" split on commas, so the vocabulary holds both
    "b" and " b" (leading space) variants. We pick whichever variant exists and
    fall back to fuzzy matching for typos ("machne learning").

    Returns (model_text, matches) where matches is a list of dicts:
        {"input", "token", "how": exact|fuzzy|none}
    """
    vocab = vectorizer.vocabulary_
    stripped = sorted({t.strip() for t in vocab})
    tokens, matches, seen = [], [], set()

    for raw in skills:
        s = raw.strip().lower()
        if not s:
            continue
        how, base = "none", None
        if (" " + s) in vocab or s in vocab:
            how, base = "exact", s
        else:
            close = difflib.get_close_matches(s, stripped, n=1, cutoff=0.84)
            if close:
                how, base = "fuzzy", close[0]
        token = None
        if base is not None:
            token = (" " + base) if (" " + base) in vocab else base
            if token not in seen:
                seen.add(token)
                tokens.append(token)
        matches.append({"input": raw.strip(), "token": base, "how": how})

    # Joined with bare commas so each token keeps its exact spacing
    return ",".join(tokens), matches


# ---------------------------------------------------------------
# 2-4. Prediction and explanation
# ---------------------------------------------------------------
def predict(model_text, model, vectorizer):
    X = vectorizer.transform([model_text])
    if X.nnz == 0:
        return X, None
    return X, model.predict_proba(X)[0]


def explain(X, model_text, model, vectorizer, label_encoder):
    """Everything needed to visualise how the forest reached its answer."""
    feature_names = vectorizer.get_feature_names_out()
    probs = model.predict_proba(X)[0]
    top = int(np.argmax(probs))
    classes = list(label_encoder.classes_)

    row = X.tocoo()
    tfidf = sorted(
        ({"skill": feature_names[j].strip(), "weight": float(v)} for j, v in zip(row.col, row.data)),
        key=lambda d: -d["weight"],
    )

    # Each tree's own vote (majority class in the leaf the input lands in)
    votes = np.array([int(est.predict(X)[0]) for est in model.estimators_])
    vote_counts = np.bincount(votes, minlength=len(classes))

    # Leave-one-out: how much does the top career's probability drop
    # if the student had NOT listed each skill?
    tokens = model_text.split(",")
    influence = []
    if len(tokens) > 1:
        variants = [",".join(t for k, t in enumerate(tokens) if k != i) for i in range(len(tokens))]
        drop_probs = model.predict_proba(vectorizer.transform(variants))[:, top]
        for tok, p in zip(tokens, drop_probs):
            influence.append({"skill": tok.strip(), "impact": float(probs[top] - p)})
        influence.sort(key=lambda d: -d["impact"])

    return {
        "classes": classes,
        "probs": probs.tolist(),
        "top_index": top,
        "tfidf": tfidf,
        "votes": votes.tolist(),
        "vote_counts": vote_counts.tolist(),
        "influence": influence,
        "n_features": len(feature_names),
    }


def default_tree_index(votes, top_index, model, X):
    """Pick a tree that agrees with the forest and has the shortest (most readable) path."""
    best, best_len = 0, None
    for i, (v, est) in enumerate(zip(votes, model.estimators_)):
        if v != top_index:
            continue
        length = est.decision_path(X).nnz
        if best_len is None or length < best_len:
            best, best_len = i, length
    return best


def tree_path(estimator, X, feature_names, classes):
    """The ordered list of decisions one tree makes for this input."""
    tree = estimator.tree_
    nodes = estimator.decision_path(X).indices  # root -> leaf (node ids increase with depth)
    x = X.toarray()[0]
    steps = []
    for node in nodes:
        dist = tree.value[node][0]
        dist = dist / dist.sum() if dist.sum() else dist
        step = {
            "node": int(node),
            "samples": int(tree.n_node_samples[node]),
            "class": classes[int(np.argmax(dist))],
            "purity": float(dist.max()),
        }
        if tree.children_left[node] != tree.children_right[node]:
            f = tree.feature[node]
            step.update(
                feature=feature_names[f].strip(),
                threshold=float(tree.threshold[node]),
                value=float(x[f]),
                went_right=bool(x[f] > tree.threshold[node]),
            )
        steps.append(step)
    return steps


# ---------------------------------------------------------------
# 5. Surrogate decision tree
# ---------------------------------------------------------------
def build_surrogate(model, vectorizer, label_encoder, dataset_path="Career_Dataset.xlsx", max_depth=4):
    """
    Train a shallow decision tree to imitate the Random Forest on the whole
    dataset. It's a readable approximation of the forest's logic; `fidelity`
    says how often it agrees with the forest.
    """
    df = pd.read_excel(dataset_path).drop_duplicates()
    df = df[df["Skill"].notna() & (df["Skill"].str.strip() != "")]
    X = vectorizer.transform(df["Skill"].apply(normalize_skills))
    rf_pred = model.predict(X)
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=15, random_state=RANDOM_STATE)
    tree.fit(X, rf_pred)
    surrogate_pred = tree.predict(X)
    y_true = label_encoder.transform(df["Career"])
    return {
        "tree": tree,
        "fidelity": float((surrogate_pred == rf_pred).mean()),
        "accuracy": float((surrogate_pred == y_true).mean()),
        "n_rows": int(X.shape[0]),
    }


def surrogate_path(surrogate_tree, X):
    return set(int(n) for n in surrogate_tree.decision_path(X).indices)


# ---------------------------------------------------------------
# 6. Role scoring
# ---------------------------------------------------------------
def _overlap(user, role_items):
    if not role_items or not user:
        return 0.0
    hits = len(set(user) & set(role_items))
    return min(1.0, hits / min(len(role_items), max(len(user), 1)))


def _skill_hits(skill_text, terms):
    text = skill_text.lower()
    return [t for t in terms if t in text]


def score_roles(profile, ml_probs, classes):
    """
    Rank every role in the catalog.

    profile keys: skills (list), interests (list of keys), subjects (list),
                  traits (dict 1-5), priorities (list)
    ml_probs:     array of class probabilities, or None if no skill was recognised
    """
    skill_text = ", ".join(profile["skills"])
    ml_by_class = dict(zip(classes, ml_probs)) if ml_probs is not None else {}
    ml_max = max(ml_probs) if ml_probs is not None else 0
    ml_weight = ML_WEIGHT if ml_probs is not None else 0.0

    results = []
    for role in ck.ROLES:
        hits = _skill_hits(skill_text, role["match"])
        trait_gap = np.mean([abs(profile["traits"][t] - role["traits"][t]) for t in ck.TRAITS])
        parts = {
            "interests": _overlap(profile["interests"], role["interests"]),
            "work_style": 1 - trait_gap / 4,
            "subjects": _overlap(profile["subjects"], role["subjects"]),
            "skills": min(1.0, len(hits) / max(3, len(role["match"]) * 0.6)),
            "priorities": _overlap(profile["priorities"], role["priorities"]),
        }
        fit = sum(FIT_WEIGHTS[k] * v for k, v in parts.items())
        # ML probability normalised so the forest's top class counts as 1.0
        ml_score = ml_by_class.get(role["career"], 0) / ml_max if ml_max else 0.0
        final = ml_weight * ml_score + (1 - ml_weight) * fit
        results.append({
            "role": role["name"],
            "career": role["career"],
            "score": float(final),
            "ml_prob": float(ml_by_class.get(role["career"], 0)),
            "ml_part": float(ml_weight * ml_score),
            "fit": float(fit),
            "fit_parts": {k: float((1 - ml_weight) * FIT_WEIGHTS[k] * v) for k, v in parts.items()},
            "raw_parts": {k: float(v) for k, v in parts.items()},
            "skill_hits": hits,
        })
    results.sort(key=lambda r: -r["score"])
    return results, ml_weight


# ---------------------------------------------------------------
# 7. Timeline planning
# ---------------------------------------------------------------
def has_skill(phase_skill, user_skills):
    """True if the student already lists this phase skill (word-boundary match either way)."""
    ps = phase_skill.lower()
    for u in user_skills:
        us = u.lower().strip()
        if not us:
            continue
        if re.search(r"(?<![\w+#])" + re.escape(us) + r"(?![\w+#])", ps):
            return True
        if len(ps) > 3 and re.search(r"(?<![\w+#])" + re.escape(ps) + r"(?![\w+#])", us):
            return True
        if difflib.SequenceMatcher(None, ps, us).ratio() > 0.85:
            return True
    return False


def plan_timeline(phases, user_skills, hours_per_week, experience):
    """
    Scale each phase's base weeks (written for ~10 h/week) by the student's
    available hours, experience level and how many of the phase skills they
    already have. Returns phases with start/end week and per-skill status.
    """
    pace = min(2.5, max(0.35, 10 / max(hours_per_week, 1)))
    exp = ck.EXPERIENCE_LEVELS.get(experience, 1.0)
    week = 0.0
    planned = []
    for i, ph in enumerate(phases):
        skills = [{"name": s, "have": has_skill(s, user_skills)} for s in ph.get("skills", [])]
        covered = sum(s["have"] for s in skills) / len(skills) if skills else 0
        base = float(ph.get("weeks", 4))
        weeks = max(1.0, round(base * pace * exp * (1 - 0.5 * covered) * 2) / 2)
        planned.append({
            "index": i + 1,
            "title": ph.get("title", f"Phase {i + 1}"),
            "skills": skills,
            "milestone": ph.get("milestone", ""),
            "coverage": covered,
            "weeks": weeks,
            "start": week,
            "end": week + weeks,
        })
        week += weeks
    return planned
