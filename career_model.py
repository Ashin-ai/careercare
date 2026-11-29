"""
AI-Based Career Recommendation System
Data cleaning, feature engineering, and ML model training/evaluation.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

RANDOM_STATE = 42

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_excel("Career_Dataset.xlsx")
print(f"Raw dataset shape: {df.shape}")

# ---------------------------------------------------------------
# 2. CLEANING
# ---------------------------------------------------------------
# Drop exact duplicate rows (Career + Skill combination repeated)
before = df.shape[0]
df = df.drop_duplicates().reset_index(drop=True)
print(f"Dropped {before - df.shape[0]} duplicate rows -> {df.shape[0]} rows remain")

# Drop rows with missing/empty skill text
df = df[df["Skill"].notna() & (df["Skill"].str.strip() != "")].reset_index(drop=True)

# Normalize the skill text: lowercase, strip extra whitespace around commas
def normalize_skills(text):
    parts = [p.strip().lower() for p in str(text).split(",") if p.strip()]
    return ", ".join(parts)

df["Skill_clean"] = df["Skill"].apply(normalize_skills)

print("\nClass distribution after cleaning:")
print(df["Career"].value_counts())

# ---------------------------------------------------------------
# 3. FEATURE ENGINEERING (TF-IDF on skill text)
# ---------------------------------------------------------------
# TF-IDF handles the messy, free-text, variable-length skill lists better
# than manual one-hot encoding, since it naturally weights rare/important
# skill terms without needing a hand-built vocabulary.
vectorizer = TfidfVectorizer(
    token_pattern=r"[^,]+",   # treat each comma-separated skill as one token
    lowercase=True,
    min_df=2                  # ignore skills that appear in only 1 row (likely typos)
)
X = vectorizer.fit_transform(df["Skill_clean"])
print(f"\nTF-IDF feature matrix shape: {X.shape}")

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["Career"])
print("Career classes:", list(label_encoder.classes_))

# ---------------------------------------------------------------
# 4. TRAIN / TEST SPLIT (stratified due to class imbalance)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ---------------------------------------------------------------
# 5. TRAIN MODELS
# ---------------------------------------------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"),
    "KNN": KNeighborsClassifier(n_neighbors=7)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    results[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1-score : {f1:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

# ---------------------------------------------------------------
# 6. SUMMARY TABLE
# ---------------------------------------------------------------
summary_df = pd.DataFrame(results).T
print("\n" + "=" * 50)
print("MODEL COMPARISON SUMMARY")
print("=" * 50)
print(summary_df.round(3))

best_model_name = summary_df["f1"].idxmax()
print(f"\nBest performing model (by macro F1-score): {best_model_name}")

# ---------------------------------------------------------------
# 7. SAMPLE PREDICTION FUNCTION (for future GenAI integration)
# ---------------------------------------------------------------
def recommend_career(skill_text, model, vectorizer, label_encoder, top_n=2):
    """Given a free-text skill description, return top-N recommended careers."""
    cleaned = normalize_skills(skill_text)
    features = vectorizer.transform([cleaned])
    probs = model.predict_proba(features)[0]
    top_indices = np.argsort(probs)[::-1][:top_n]
    return [(label_encoder.classes_[i], round(probs[i], 3)) for i in top_indices]

# Example usage
best_model = models[best_model_name]
sample_input = "Machine Learning, Python, Deep Learning, Statistics"
recommendation = recommend_career(sample_input, best_model, vectorizer, label_encoder)
print(f"\nSample input skills: '{sample_input}'")
print(f"Recommended careers: {recommendation}")

# Save summary for reporting
summary_df.to_csv("model_comparison_results.csv")
print("\nSaved model_comparison_results.csv")
