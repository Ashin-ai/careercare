import os

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

import auth
import core
import recommender as rec
import theme

theme.hero("Model performance",
           "How accurate the career-prediction model is, measured on students it never saw during training.",
           pill="Evaluation")


@st.cache_data(show_spinner="Measuring the model…", max_entries=3)
def headline_scores(_stamp):
    """Accuracy, precision, recall and F1 of the deployed model on the held-out 20% test set."""
    model, vectorizer, label_encoder = core.load_artifacts()
    df = pd.read_excel("Career_Dataset.xlsx").drop_duplicates()
    df = df[df["Skill"].notna() & (df["Skill"].astype(str).str.strip() != "")]
    X = vectorizer.transform(df["Skill"].apply(rec.normalize_skills))
    y = label_encoder.transform(df["Career"])
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pred = model.predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "F1-score": f1_score(y_test, pred, average="macro", zero_division=0),
        "n_test": int(X_test.shape[0]),
    }


if auth.has_role("counselor", "admin"):
    # staff get the full evaluation: comparison, confusion matrix, cross-validation, per-career report
    try:
        import evaluation
    except ImportError:
        st.info("The model evaluation module isn't available yet.", icon=":material/hourglass_empty:")
    else:
        evaluation.render_page()
else:
    # students: just the four headline scores, explained simply
    stamp = tuple(os.path.getmtime(f) for f in core.MODEL_FILES if os.path.exists(f))
    s = headline_scores(stamp)
    with st.container(horizontal=True):
        st.metric("Accuracy", f"{s['Accuracy']:.1%}", border=True,
                  help="Out of every 100 test students, how many got the right career area.")
        st.metric("Precision", f"{s['Precision']:.1%}", border=True,
                  help="When the model suggests a career, how often that suggestion is right.")
        st.metric("Recall", f"{s['Recall']:.1%}", border=True,
                  help="Of the students who truly fit a career, how many the model correctly finds.")
        st.metric("F1-score", f"{s['F1-score']:.1%}", border=True,
                  help="One number that balances precision and recall.")

    st.markdown(
        f"""
- **Accuracy:** about **{round(s['Accuracy'] * 100)} out of 100** students get the right career area.
- **Precision:** when the model suggests a career, it's right **{s['Precision']:.0%}** of the time.
- **Recall:** it finds **{s['Recall']:.0%}** of the students who truly fit each career.
- **F1-score:** a single score that balances precision and recall: **{s['F1-score']:.0%}**.
"""
    )
    st.caption(f"Measured on {s['n_test']:,} students the model never saw during training. Precision, recall and "
               "F1 are averaged over the 6 career areas so every career counts equally. The model predicts a "
               "broad career area; your specific roles also use your interests, subjects and work style.")
