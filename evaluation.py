"""
Model performance page
-----------------------
render_page() draws a full evaluation of the career-prediction model:

  * headline metrics of the deployed Random Forest on the held-out test set
  * comparison with Decision Tree, KNN and Logistic Regression on the same split
  * 5-fold stratified cross-validation (is the score stable, or a lucky split?)
  * confusion matrix and per-career precision / recall / F1
  * most influential skills and the class balance of the dataset
  * how it was evaluated, and known limitations

The split exactly reproduces train_and_save.py (drop duplicates, 80/20,
stratified, random_state=42), so the test rows were never seen in training.
All heavy work is cached; the cache is keyed on the model file's timestamp, so
a retrained model is picked up automatically (or call clear_cache()).
"""

import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATASET = "Career_Dataset.xlsx"
MODEL_FILES = ("rf_model.joblib", "vectorizer.joblib", "label_encoder.joblib")

# Colour-blind-validated categorical order (slots 1-4) and a one-hue green ramp
MODEL_COLORS = {"Random Forest": "#2a78d6", "Decision Tree": "#eb6834", "KNN": "#1baf7a",
                "Logistic Regression": "#eda100"}
GREEN_RAMP = ["#F4EDDC", "#9CC5A9", "#2F7A55", "#163A2C"]
SHORT = {
    "Artificial Intelligence": "AI",
    "Data Science": "Data Science",
    "Development": "Development",
    "Security": "Security",
    "Software Development and Engineering": "Software Eng.",
    "User Experience (UX) and User Interface (UI) Design": "UX/UI Design",
}


def _normalize(text):
    return ", ".join(p.strip().lower() for p in str(text).split(",") if p.strip())


def _model_stamp():
    return tuple(os.path.getmtime(f) if os.path.exists(f) else 0 for f in MODEL_FILES + (DATASET,))


def _scores(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-score": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


@st.cache_data(show_spinner="Evaluating the model… (first time only, about 20 seconds)", max_entries=3)
def compute(_stamp):
    """All metrics as plain, cacheable data. `_stamp` changes when the model files change."""
    model = joblib.load(MODEL_FILES[0])
    vectorizer = joblib.load(MODEL_FILES[1])
    label_encoder = joblib.load(MODEL_FILES[2])
    classes = list(label_encoder.classes_)

    df = pd.read_excel(DATASET).drop_duplicates().reset_index(drop=True)
    df = df[df["Skill"].notna() & (df["Skill"].astype(str).str.strip() != "")].reset_index(drop=True)
    X = vectorizer.transform(df["Skill"].apply(_normalize))
    y = label_encoder.transform(df["Career"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    # --- deployed model on the held-out test set ---
    y_pred = model.predict(X_test)
    headline = _scores(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=classes, output_dict=True, zero_division=0)
    per_class = [{"Career": c, "Short": SHORT.get(c, c), "Precision": report[c]["precision"],
                  "Recall": report[c]["recall"], "F1-score": report[c]["f1-score"],
                  "Test rows": int(report[c]["support"])} for c in classes]
    cm = confusion_matrix(y_test, y_pred, labels=range(len(classes)))

    # --- same split, other algorithms ---
    rivals = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    }
    comparison = [{"Model": "Random Forest", **headline, "Deployed": True}]
    for name, clf in rivals.items():
        clf.fit(X_train, y_train)
        comparison.append({"Model": name, **_scores(y_test, clf.predict(X_test)), "Deployed": False})

    # --- 5-fold cross-validation: the Random Forest recipe, and the strongest rival ---
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"Accuracy": "accuracy", "F1-score": "f1_macro"}
    cv = cross_validate(
        RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
        X, y, cv=splitter, scoring=scoring,
    )
    folds = [{"Fold": i + 1, "Accuracy": float(a), "F1-score": float(f)}
             for i, (a, f) in enumerate(zip(cv["test_Accuracy"], cv["test_F1-score"]))]
    rival_name = max(comparison[1:], key=lambda c: c["F1-score"])["Model"]
    rival_cv = cross_validate(rivals[rival_name], X, y, cv=splitter, scoring=scoring)
    rival_folds = {"Model": rival_name,
                   "Accuracy": [float(a) for a in rival_cv["test_Accuracy"]],
                   "F1-score": [float(f) for f in rival_cv["test_F1-score"]]}

    # --- feature importance (merge " python" / "python" style duplicates) ---
    imp = {}
    for name, value in zip(vectorizer.get_feature_names_out(), model.feature_importances_):
        imp[name.strip()] = imp.get(name.strip(), 0.0) + float(value)
    top_features = sorted(imp.items(), key=lambda kv: -kv[1])[:15]

    counts = df["Career"].value_counts()
    return {
        "classes": classes,
        "headline": headline,
        "per_class": per_class,
        "cm": cm.tolist(),
        "comparison": comparison,
        "folds": folds,
        "rival_folds": rival_folds,
        "top_features": top_features,
        "class_counts": [{"Career": c, "Short": SHORT.get(c, c), "Rows": int(counts.get(c, 0))} for c in classes],
        "n_rows": int(X.shape[0]),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X.shape[1]),
        "n_trees": int(getattr(model, "n_estimators", 0)),
    }


def clear_cache():
    compute.clear()


# =================================================================
# Charts
# =================================================================
def _chart_comparison(comparison):
    rows = [{"Model": c["Model"], "Metric": m, "Score": c[m]}
            for c in comparison for m in ("Accuracy", "Precision", "Recall", "F1-score")]
    df = pd.DataFrame(rows)
    models = [c["Model"] for c in comparison]
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3, height=9).encode(
        y=alt.Y("Metric:N", title=None, sort=["Accuracy", "Precision", "Recall", "F1-score"]),
        yOffset=alt.YOffset("Model:N", sort=models),
        # clamp=True makes bars start at 50% instead of spilling past the axis from 0
        x=alt.X("Score:Q", title="Score on the held-out test set (axis starts at 50%)",
                scale=alt.Scale(domain=[0.5, 1], clamp=True), axis=alt.Axis(format="%")),
        color=alt.Color("Model:N", sort=models, legend=alt.Legend(title=None, orient="bottom"),
                        scale=alt.Scale(domain=models, range=[MODEL_COLORS[m] for m in models])),
        tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".1%")],
    ).properties(height=alt.Step(12))


def _chart_confusion(cm, classes):
    shorts = [SHORT.get(c, c) for c in classes]
    rows = []
    for i, actual in enumerate(shorts):
        total = sum(cm[i]) or 1
        for j, predicted in enumerate(shorts):
            rows.append({"Actual": actual, "Predicted": predicted, "Count": cm[i][j],
                         "Share": cm[i][j] / total, "Correct": i == j})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=shorts, title="Predicted career",
                axis=alt.Axis(orient="top", labelAngle=0, labelOverlap=False, labelLimit=68, labelFontSize=10)),
        y=alt.Y("Actual:N", sort=shorts, title="Actual career"),
    )
    cells = base.mark_rect(stroke="#FBF7EE", strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color("Share:Q", title="Share of actual", scale=alt.Scale(range=GREEN_RAMP, domain=[0, 1]),
                        legend=alt.Legend(format="%", orient="right")),
        tooltip=["Actual", "Predicted", "Count", alt.Tooltip("Share:Q", format=".0%", title="Share of this career")],
    )
    text = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="Count:Q",
        color=alt.condition("datum.Share > 0.5", alt.value("#FFFFFF"), alt.value("#1E2B26")),
    )
    return (cells + text).properties(height=alt.Step(46), width=alt.Step(70))


def _chart_folds(folds):
    df = pd.DataFrame(folds).melt(id_vars="Fold", var_name="Metric", value_name="Score")
    mean = df.groupby("Metric", as_index=False)["Score"].mean()
    colors = alt.Scale(domain=["Accuracy", "F1-score"], range=["#2F7A55", "#D9A93E"])
    lo = max(0.0, np.floor((df["Score"].min() - 0.03) * 20) / 20)  # zoom in, rounded down to 5%
    y_scale = alt.Scale(domain=[lo, 1])
    points = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2).encode(
        x=alt.X("Fold:O", title="Cross-validation fold", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Score:Q", title=f"Score (axis starts at {lo:.0%})", scale=y_scale, axis=alt.Axis(format="%")),
        color=alt.Color("Metric:N", scale=colors, legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Fold", "Metric", alt.Tooltip("Score:Q", format=".1%")],
    )
    rules = alt.Chart(mean).mark_rule(strokeDash=[4, 4], strokeWidth=1.5).encode(
        y=alt.Y("Score:Q", scale=y_scale), color=alt.Color("Metric:N", scale=colors, legend=None),
        tooltip=["Metric", alt.Tooltip("Score:Q", format=".1%", title="Mean")],
    )
    return (rules + points).properties(height=260)


def _chart_per_class(per_class):
    df = pd.DataFrame(per_class).melt(id_vars=["Career", "Short", "Test rows"],
                                      value_vars=["Precision", "Recall", "F1-score"],
                                      var_name="Metric", value_name="Score")
    metrics = ["Precision", "Recall", "F1-score"]
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3, height=8).encode(
        y=alt.Y("Short:N", title=None, sort=[p["Short"] for p in per_class]),
        yOffset=alt.YOffset("Metric:N", sort=metrics),
        x=alt.X("Score:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Metric:N", sort=metrics, legend=alt.Legend(title=None, orient="bottom"),
                        scale=alt.Scale(domain=metrics, range=["#2a78d6", "#eb6834", "#1baf7a"])),
        tooltip=["Career", "Metric", alt.Tooltip("Score:Q", format=".1%"), "Test rows"],
    ).properties(height=alt.Step(10))


def _chart_bars(rows, label, value, fmt, title, color="#2F7A55"):
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{value}:Q", title=title),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=14, color=color).encode(
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=fmt)])
    text = base.mark_text(align="left", dx=4, fontSize=10, color="#55635C").encode(
        text=alt.Text(f"{value}:Q", format=fmt))
    return (bars + text).properties(height=alt.Step(24))


# =================================================================
# Page
# =================================================================
def render_page():
    missing = [f for f in MODEL_FILES + (DATASET,) if not os.path.exists(f)]
    if missing:
        st.error(f"Missing files: {', '.join(missing)}. Run `python train_and_save.py` first.")
        return

    st.header("Model performance")
    st.caption("How well the career-prediction model works, measured on students it never saw during training.")

    data = compute(_model_stamp())
    h = data["headline"]
    best_rival = max((c for c in data["comparison"] if not c["Deployed"]), key=lambda c: c["F1-score"])

    with st.container(horizontal=True):
        st.metric("Test accuracy", f"{h['Accuracy']:.1%}", border=True,
                  help="Share of test students whose career area was predicted exactly right.")
        st.metric("Precision (macro)", f"{h['Precision']:.1%}", border=True,
                  help="When the model predicts a career, how often it is right, averaged over the 6 careers.")
        st.metric("Recall (macro)", f"{h['Recall']:.1%}", border=True,
                  help="Of the students who really belong to a career, how many the model finds, averaged over careers.")
        st.metric("F1-score (macro)", f"{h['F1-score']:.1%}", border=True,
                  delta=f"{h['F1-score'] - best_rival['F1-score']:+.1%} vs {best_rival['Model']}",
                  help="Balance of precision and recall. 'Macro' treats every career equally, even small ones.")

    st.caption(f"Random Forest with {data['n_trees']} trees · {data['n_rows']:,} unique students after cleaning · "
               f"{data['n_train']:,} for training, {data['n_test']:,} held out for testing · "
               f"{data['n_features']} skill features (TF-IDF)")

    tab1, tab2, tab3, tab4 = st.tabs([":material/leaderboard: Model comparison",
                                      ":material/grid_on: Errors by career",
                                      ":material/repeat: Cross-validation",
                                      ":material/dataset: Data & features"])

    with tab1:
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.subheader("Random Forest vs. other algorithms")
            st.altair_chart(_chart_comparison(data["comparison"]), width="stretch")
        with c2:
            st.subheader("What this shows")
            st.markdown(
                f"All four algorithms were trained on the **same {data['n_train']:,} students** and tested on the "
                f"**same {data['n_test']:,} unseen students**."
            )
            if h["F1-score"] >= best_rival["F1-score"]:
                st.markdown("Random Forest is deployed because it scores highest: averaging 200 varied decision "
                            "trees cancels out the mistakes any single tree makes.")
            else:
                st.info(
                    f"**Honest finding:** {best_rival['Model']} scores higher on macro F1 "
                    f"({best_rival['F1-score']:.1%} vs {h['F1-score']:.1%}) with similar accuracy "
                    f"({best_rival['Accuracy']:.1%} vs {h['Accuracy']:.1%}). Random Forest is kept because its "
                    "trees power the step-by-step explanations students see (tree votes, decision paths). "
                    "Switching would trade some explainability for better balance across small careers.",
                    icon=":material/lightbulb:",
                )
        table = pd.DataFrame(data["comparison"])
        table["Model"] = np.where(table["Deployed"], table["Model"] + " (deployed)", table["Model"])
        st.dataframe(
            table.drop(columns="Deployed"), hide_index=True, width="stretch",
            column_config={m: st.column_config.ProgressColumn(m, format="percent", min_value=0, max_value=1)
                           for m in ("Accuracy", "Precision", "Recall", "F1-score")},
        )

    with tab2:
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.subheader("Confusion matrix")
            st.altair_chart(_chart_confusion(data["cm"], data["classes"]), width="content")
            st.caption("Rows are the true career, columns the model's prediction. The diagonal is correct "
                       "predictions; anything off the diagonal is a mix-up. Darker = larger share of that career.")
        with c2:
            st.subheader("Per-career scores")
            st.altair_chart(_chart_per_class(data["per_class"]), width="stretch")
            weakest = min(data["per_class"], key=lambda p: p["F1-score"])
            st.caption(f"Weakest career: **{weakest['Career']}** (F1 {weakest['F1-score']:.0%}, "
                       f"{weakest['Test rows']} test students). Careers with fewer examples or overlapping skills "
                       "are harder to tell apart.")

    with tab3:
        folds = data["folds"]
        acc = np.array([f["Accuracy"] for f in folds])
        f1 = np.array([f["F1-score"] for f in folds])
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.subheader("5-fold cross-validation")
            st.altair_chart(_chart_folds(folds), width="stretch")
        with c2:
            rv = data["rival_folds"]
            r_acc, r_f1 = np.array(rv["Accuracy"]), np.array(rv["F1-score"])
            st.dataframe(
                pd.DataFrame([
                    {"Model": "Random Forest (deployed)", "Mean accuracy": f"{acc.mean():.1%} ± {acc.std():.1%}",
                     "Mean F1-score": f"{f1.mean():.1%} ± {f1.std():.1%}"},
                    {"Model": rv["Model"], "Mean accuracy": f"{r_acc.mean():.1%} ± {r_acc.std():.1%}",
                     "Mean F1-score": f"{r_f1.mean():.1%} ± {r_f1.std():.1%}"},
                ]),
                hide_index=True, width="stretch",
            )
            st.markdown(
                "The data is split into 5 equal parts. Each model is trained 5 times, each time tested on a "
                "different part it didn't see. A **small spread (±)** means the score is reliable and not the "
                "result of one lucky train/test split."
            )
            if r_f1.mean() - f1.mean() > f1.std() + r_f1.std():
                st.caption(f"{rv['Model']}'s F1 advantage is larger than the fold-to-fold spread, so it is a real "
                           "difference rather than noise.")

    with tab4:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.subheader("Most influential skills")
            st.altair_chart(_chart_bars([{"Skill": k, "Importance": v} for k, v in data["top_features"]],
                                        "Skill", "Importance", ".3f", "Importance in the Random Forest"),
                            width="stretch")
            st.caption("How much each skill reduces uncertainty across all 200 trees' questions.")
        with c2:
            st.subheader("Students per career in the dataset")
            st.altair_chart(_chart_bars(data["class_counts"], "Short", "Rows", ",d", "Unique students",
                                        color="#9CC5A9"), width="stretch")
            counts = [c["Rows"] for c in data["class_counts"]]
            st.caption(f"The largest career has {max(counts) / max(min(counts), 1):.1f}× the examples of the "
                       "smallest, so the model uses balanced class weights and we report macro scores.")

    with st.expander(":material/info: How the model was evaluated, and its limitations"):
        st.markdown(
            f"""
**Method**
- Duplicate rows and empty skill lists were removed, then skills were lower-cased and split on commas.
- Skills were converted to numbers with TF-IDF ({data['n_features']} features), so rare, specific skills weigh more.
- The data was split 80/20 with the same proportion of each career in both parts (stratified split, fixed seed 42).
- Scores are **macro** averages: every career counts equally, so small careers aren't hidden by large ones.

**Limitations**
- The dataset is self-reported and noisy (typos and some unrelated entries); the model can only be as good as it.
- It predicts 6 broad career areas. The specific role (e.g. Data Analyst vs. Data Engineer) comes from the
  profile-fit score, which is rule-based and not measured here.
- The simplified decision tree shown to students is an approximation of the forest, not the model itself.
- Scores describe this dataset. Real students may differ, which is why counselors can review and override results.
"""
        )
