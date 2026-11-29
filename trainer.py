"""
Retrain the Random Forest with feedback from real use.

Extra rows come from db.training_examples() (counselor overrides and thumbs-up
feedback). They are added to the TRAINING split only; the model is always
evaluated on the same held-out test split as train_and_save.py, so "before"
and "after" accuracy are directly comparable.

The new model is only activated if it's not worse than the current one (within
a small tolerance); the old model files are backed up to model_backups/.
"""

import os
import shutil
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from core import MODEL_FILES
from recommender import normalize_skills

RANDOM_STATE = 42
TOLERANCE = 0.005  # accept the new model if it's at most 0.5 points worse (noise)


def _load_dataset(path="Career_Dataset.xlsx"):
    df = pd.read_excel(path).drop_duplicates().reset_index(drop=True)
    df = df[df["Skill"].notna() & (df["Skill"].str.strip() != "")].reset_index(drop=True)
    df["Skill_clean"] = df["Skill"].apply(normalize_skills)
    return df


def retrain(extra_rows):
    """
    extra_rows: list of {"skills": str, "career": str}
    Returns a dict with before/after accuracy and the new (not yet saved) artifacts.
    """
    df = _load_dataset()
    current_model, current_vec, label_encoder = (joblib.load(f) for f in MODEL_FILES)
    classes = set(label_encoder.classes_)

    # Same split as train_and_save.py
    y = label_encoder.transform(df["Career"])
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.2,
                                           random_state=RANDOM_STATE, stratify=y)
    test_text, y_test = df["Skill_clean"].iloc[idx_test], y[idx_test]

    before = float((current_model.predict(current_vec.transform(test_text)) == y_test).mean())

    extra = [r for r in extra_rows if r["career"] in classes and normalize_skills(r["skills"])]
    train_text = list(df["Skill_clean"].iloc[idx_train]) + [normalize_skills(r["skills"]) for r in extra]
    y_train = np.concatenate([y[idx_train], label_encoder.transform([r["career"] for r in extra])]) \
        if extra else y[idx_train]

    vectorizer = TfidfVectorizer(token_pattern=r"[^,]+", lowercase=True, min_df=2)
    X_train = vectorizer.fit_transform(train_text)
    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced")
    model.fit(X_train, y_train)
    after = float((model.predict(vectorizer.transform(test_text)) == y_test).mean())

    return {
        "before": before, "after": after, "extra_rows": len(extra),
        "skipped_rows": len(extra_rows) - len(extra),
        "better": after >= before - TOLERANCE,
        "artifacts": (model, vectorizer, label_encoder),
    }


def activate(result):
    """Back up the current model files and save the retrained ones."""
    backup_dir = os.path.join("model_backups", datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(backup_dir, exist_ok=True)
    for name in MODEL_FILES:
        if os.path.exists(name):
            shutil.copy2(name, backup_dir)
    for obj, name in zip(result["artifacts"], MODEL_FILES):
        joblib.dump(obj, name)
    return backup_dir
