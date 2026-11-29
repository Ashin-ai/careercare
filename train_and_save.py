"""
AI-Based Career Recommendation System
Trains the final model (Random Forest, selected via comparison), saves all
artifacts needed by the Streamlit app, and generates report-ready plots.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

RANDOM_STATE = 42

# ---------------------------------------------------------------
# 1. LOAD + CLEAN
# ---------------------------------------------------------------
df = pd.read_excel("Career_Dataset.xlsx")
df = df.drop_duplicates().reset_index(drop=True)
df = df[df["Skill"].notna() & (df["Skill"].str.strip() != "")].reset_index(drop=True)


def normalize_skills(text):
    parts = [p.strip().lower() for p in str(text).split(",") if p.strip()]
    return ", ".join(parts)


df["Skill_clean"] = df["Skill"].apply(normalize_skills)

# ---------------------------------------------------------------
# 2. FEATURES + LABELS
# ---------------------------------------------------------------
vectorizer = TfidfVectorizer(token_pattern=r"[^,]+", lowercase=True, min_df=2)
X = vectorizer.fit_transform(df["Skill_clean"])

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["Career"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------
# 3. TRAIN FINAL MODEL (Random Forest — best performer from comparison)
# ---------------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------------------------------------------------------
# 4. CONFUSION MATRIX PLOT
# ---------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(8, 7))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title("Random Forest — Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("Saved confusion_matrix.png")

# ---------------------------------------------------------------
# 5. FEATURE IMPORTANCE PLOT (top 15 skills)
# ---------------------------------------------------------------
importances = model.feature_importances_
feature_names = np.array(vectorizer.get_feature_names_out())
top_idx = np.argsort(importances)[::-1][:15]

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(feature_names[top_idx][::-1], importances[top_idx][::-1], color="#4C72B0")
ax.set_xlabel("Importance")
ax.set_title("Top 15 Most Influential Skills (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("Saved feature_importance.png")

# ---------------------------------------------------------------
# 6. SAVE MODEL ARTIFACTS FOR THE APP
# ---------------------------------------------------------------
joblib.dump(model, "rf_model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")
joblib.dump(label_encoder, "label_encoder.joblib")
print("Saved rf_model.joblib, vectorizer.joblib, label_encoder.joblib")

print("\nFinal test accuracy:", model.score(X_test, y_test))
