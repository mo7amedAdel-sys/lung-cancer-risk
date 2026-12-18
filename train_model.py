"""Lung cancer survey classification: leakage-free benchmark + explainability.

All balancing happens inside cross-validation folds, no synthetic patients are
generated, and the test split is used exactly once, for the final report.

Model comparison, the balancing ablation, hyper-parameter tuning, calibration
and threshold selection use only the *development set* (train + validation).
The test split is touched only by the final evaluation and the SHAP plots.

Usage: python train_model.py [--out-dir DIR]   (default DIR = assets/)
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
try:
    get_ipython  # running inside Jupyter: keep the inline backend
except NameError:
    matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SEED = 42

SYMPTOMS = [
    "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE", "CHRONIC_DISEASE",
    "FATIGUE", "ALLERGY", "WHEEZING", "ALCOHOL_CONSUMING", "COUGHING",
    "SHORTNESS_OF_BREATH", "SWALLOWING_DIFFICULTY", "CHEST_PAIN",
]
BASE_FEATURES = ["GENDER", "AGE"] + SYMPTOMS
FEATURES = BASE_FEATURES + ["SYMPTOM_COUNT"]

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc", "balanced_accuracy"]

plt.rcParams.update(
    {
        "figure.facecolor": "#161b25", "axes.facecolor": "#1e2535",
        "axes.edgecolor": "#2a3347", "axes.labelcolor": "#dce6f0",
        "axes.titlecolor": "#dce6f0", "xtick.color": "#6a7d96",
        "ytick.color": "#6a7d96", "text.color": "#dce6f0",
        "grid.color": "#2a3347", "grid.alpha": 0.4, "savefig.facecolor": "#161b25",
    }
)


# 1. DATA -------------------------------------------------------------------
def load_clean(path: Path | str = "survey_lung_cancer.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.rename(
        columns={
            "CHRONIC DISEASE": "CHRONIC_DISEASE",
            "ALCOHOL CONSUMING": "ALCOHOL_CONSUMING",
            "SHORTNESS OF BREATH": "SHORTNESS_OF_BREATH",
            "SWALLOWING DIFFICULTY": "SWALLOWING_DIFFICULTY",
            "CHEST PAIN": "CHEST_PAIN",
        }
    )
    df = df.drop_duplicates().reset_index(drop=True)

    df["GENDER"] = df["GENDER"].str.strip().map({"M": 1, "F": 0})
    df["LUNG_CANCER"] = df["LUNG_CANCER"].str.strip().map({"YES": 1, "NO": 0})
    for column in SYMPTOMS:
        df[column] = df[column] - 1

    df["SYMPTOM_COUNT"] = df[SYMPTOMS].sum(axis=1)
    return df


def plot_class_distribution(df: pd.DataFrame, path: Path):
    counts = df["LUNG_CANCER"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.pie(
        counts, labels=["No cancer", "Cancer"], colors=["#00c9a7", "#e63946"],
        autopct="%1.1f%%", startangle=90, pctdistance=0.75,
        wedgeprops=dict(edgecolor="#0e1117", linewidth=3, width=0.55),
    )
    ax.set_title("Class distribution", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_symptom_count(df: pd.DataFrame, path: Path):
    table = (
        df.groupby(["SYMPTOM_COUNT", "LUNG_CANCER"]).size().unstack(fill_value=0)
        .reindex(range(14), fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table.get(0, 0), width=0.38, label="No cancer", color="#00c9a7")
    ax.bar(x + 0.2, table.get(1, 0), width=0.38, label="Cancer", color="#e63946")
    ax.set_xticks(x)
    ax.set_xlabel("Number of symptoms reported")
    ax.set_ylabel("Patients")
    ax.set_title("The label is almost a function of the symptom count", fontweight="bold")
    ax.legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_splits(X, y, seed: int = SEED):
    """Stratified 70/15/15 split. Returns train, validation, test as (X, y) pairs."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def assert_disjoint_splits(*splits) -> None:
    """Fail loudly if any row index appears in more than one split."""
    seen: set = set()
    for X_part, _ in splits:
        idx = set(X_part.index)
        if seen & idx:
            raise AssertionError("splits overlap: data leakage")
        seen |= idx


# 2. EVALUATION HELPERS -------------------------------------------------------
def cross_validate_model(model, X, y) -> dict:
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    scores = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
    return {
        metric: {
            "mean": round(float(scores[f"test_{metric}"].mean()), 4),
            "std": round(float(scores[f"test_{metric}"].std()), 4),
        }
        for metric in SCORING
    }


def binary_metrics(y_true, y_score, threshold: float) -> dict:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else 0.0,
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "brier": round(float(brier_score_loss(y_true, y_score)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def tune_thresholds(y_true, y_score) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    best = int(np.argmax(f1[:-1]))
    high_recall = np.where(recall[:-1] >= 0.95)[0]
    index = int(high_recall[-1]) if len(high_recall) else best
    return {
        "best_f1": round(float(thresholds[best]), 3),
        "best_f1_value": round(float(f1[best]), 4),
        "recall_95": round(float(thresholds[index]), 3),
        "recall_at_recall_95": round(float(recall[index]), 4),
        "precision_at_recall_95": round(float(precision[index]), 4),
    }


def summarize_folds(folds_scores: dict, n_folds: int | None = None) -> dict:
    """Summarize fold scores without implying an invalid independent-fold CI.

    Repeated/overlapping CV folds are dependent observations. We therefore report
    the mean and sample standard deviation as descriptive fold variability only.
    The optional n_folds argument is retained for backward compatibility.
    """
    summary = {}
    for metric, values in folds_scores.items():
        arr = np.asarray(values, dtype=float)
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"fold scores for {metric!r} must be non-empty and finite")
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        summary[metric] = {"mean": round(mean, 4), "std": round(std, 4)}
    return summary


def cost_analysis(y_true, y_score, selected_threshold: float, path) -> dict:
    # Cost = w_fn * missed cancers + 1 * false alarms, tuned on validation only.
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    grid = np.round(np.linspace(0.01, 0.99, 99), 2)
    weights = {"1:1": 1, "5:1": 5, "10:1": 10, "20:1": 20}
    curves, summary = {}, {}
    for label, w_fn in weights.items():
        costs = []
        for t in grid:
            pred = (y_score >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
            costs.append(w_fn * fn + fp)
        costs = np.asarray(costs)
        # among equally cheap thresholds, report the highest one (fewest false alarms)
        best = int(np.where(costs == costs.min())[0][-1])
        opt_t = float(grid[best])
        pred_opt = (y_score >= opt_t).astype(int)
        _, fp_o, fn_o, _ = confusion_matrix(y_true, pred_opt, labels=[0, 1]).ravel()
        pred_sel = (y_score >= selected_threshold).astype(int)
        _, fp_s, fn_s, _ = confusion_matrix(y_true, pred_sel, labels=[0, 1]).ravel()
        curves[label] = costs
        summary[label] = {
            "fn_weight": w_fn,
            "optimal_threshold": round(opt_t, 3),
            "fn_at_optimal": int(fn_o), "fp_at_optimal": int(fp_o),
            "cost_at_optimal": int(costs[best]),
            "fn_at_selected": int(fn_s), "fp_at_selected": int(fp_s),
            "cost_at_selected": int(w_fn * fn_s + fp_s),
        }

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#00c9a7", "#4cc9f0", "#f4a261", "#e63946"]
    for (label, costs), color in zip(curves.items(), colors):
        ax.plot(grid, costs, lw=2, label=f"FN:FP = {label}", color=color)
    ax.axvline(selected_threshold, ls="--", color="#dce6f0", lw=1.2,
               label=f"Selected threshold = {selected_threshold:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Total cost on validation split",
           title="Medical-cost view: FN is k times costlier than FP")
    ax.title.set_fontweight("bold")
    ax.legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return summary


def analyze_errors(X, y, y_score, threshold: float) -> list:
    preds = (y_score >= threshold).astype(int)
    cases = []
    for i in range(len(y)):
        y_true = int(y.iloc[i])
        if y_true == int(preds[i]):
            continue
        row = X.iloc[i]
        cases.append({
            "age": int(row["AGE"]),
            "gender": "Male" if int(row["GENDER"]) == 1 else "Female",
            "symptom_count": int(row["SYMPTOM_COUNT"]),
            "symptoms": [c for c in SYMPTOMS if int(row[c]) == 1],
            "probability": round(float(y_score[i]), 4),
            "true_label": "Cancer" if y_true == 1 else "No cancer",
            "predicted": "Cancer" if int(preds[i]) == 1 else "No cancer",
            "error_type": "False positive" if y_true == 0 else "False negative",
        })
    return cases


def nested_cv_auc(X, y, n_outer: int = 5, n_inner: int = 3, seed: int = SEED) -> dict:
    """Nested CV for a tuned Random Forest: the inner loop tunes, the outer loop scores.

    GridSearchCV.best_score_ is optimistically biased because the same folds pick and
    score the winner; the outer folds here never take part in tuning.
    """
    grid = {"n_estimators": [200], "max_depth": [3, None],
            "min_samples_leaf": [1, 2], "max_features": ["sqrt", 0.7]}
    inner = GridSearchCV(
        RandomForestClassifier(random_state=seed, n_jobs=-1), grid,
        cv=StratifiedKFold(n_inner, shuffle=True, random_state=seed),
        scoring="roc_auc", n_jobs=1)
    outer = StratifiedKFold(n_outer, shuffle=True, random_state=seed)
    scores = cross_validate(inner, X, y, cv=outer, scoring=["roc_auc", "f1"], n_jobs=1)
    return summarize_folds(
        {m: scores[f"test_{m}"] for m in ("roc_auc", "f1")}, n_folds=n_outer)


def bootstrap_ci(y_true, y_score, threshold: float, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(SEED)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    values = {k: [] for k in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, ys = y_true[idx], y_score[idx]
        if yt.min() == yt.max():
            continue
        yp = (ys >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        values["accuracy"].append(accuracy_score(yt, yp))
        values["precision"].append(precision_score(yt, yp, zero_division=0))
        values["recall"].append(recall_score(yt, yp, zero_division=0))
        values["specificity"].append(tn / (tn + fp) if (tn + fp) else np.nan)
        values["f1"].append(f1_score(yt, yp, zero_division=0))
        values["roc_auc"].append(roc_auc_score(yt, ys))
    out = {}
    for metric, vals in values.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[~np.isnan(arr)]
        out[metric] = {
            "low": round(float(np.percentile(arr, 2.5)), 4),
            "high": round(float(np.percentile(arr, 97.5)), 4),
        }
    return out


def save_confusion_matrix(y_true, y_score, threshold, path):
    cm = confusion_matrix(y_true, (y_score >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="RdYlGn")
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, str(value), ha="center", va="center",
                fontsize=15, fontweight="bold")
    ax.set_xticks([0, 1], ["No cancer", "Cancer"])
    ax.set_yticks([0, 1], ["No cancer", "Cancer"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (threshold = {threshold:.2f})", fontweight="bold")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_curves(y_true, y_score, path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(fpr, tpr, color="#00c9a7", lw=2.5, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#2a3347", label="Random")
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")

    baseline = float(np.mean(y_true))
    axes[1].plot(recall, precision, color="#f4a261", lw=2.5, label=f"AP = {ap:.3f}")
    axes[1].axhline(baseline, ls="--", color="#6a7d96", lw=1.2,
                    label=f"Baseline = {baseline:.2f}")
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision")
    axes[1].legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.title.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_model_comparison(results: dict, path):
    names = [name for name in results if name != "Dummy (most frequent)"]
    aucs = [results[name]["roc_auc"]["mean"] for name in names]
    stds = [results[name]["roc_auc"]["std"] for name in names]
    f1s = [results[name]["f1"]["mean"] for name in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(names))
    ax.barh(y - 0.2, aucs, height=0.38, xerr=stds, color="#00c9a7", label="ROC-AUC")
    ax.barh(y + 0.2, f1s, height=0.38, color="#4cc9f0", label="F1")
    ax.set_yticks(y, names)
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("10-fold cross-validation score")
    ax.set_title("Model comparison on the raw dataset", fontweight="bold")
    ax.legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_calibration_plot(y_true, curves: dict, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="#2a3347", label="Perfect")
    for label, (prob_true, prob_pred) in curves.items():
        ax.plot(prob_pred, prob_true, marker="o", lw=2, label=label)
    ax.set(xlabel="Predicted probability", ylabel="Observed frequency",
           title="Calibration on the validation split")
    ax.title.set_fontweight("bold")
    ax.legend(facecolor="#1e2535", edgecolor="#2a3347", labelcolor="#dce6f0")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def explain_with_shap(model, X_background, X_explain, assets: Path):
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X_explain)

    values = explanation.values
    if values.ndim == 3:
        values = values[:, :, 1]
        base = explanation.base_values
        base = base[:, 1] if np.ndim(base) == 2 else base
        explanation = shap.Explanation(
            values=values, base_values=base, data=X_explain.values,
            feature_names=list(X_explain.columns),
        )

    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("SHAP values on the test patients", fontweight="bold")
    plt.tight_layout()
    plt.savefig(assets / "shap_beeswarm.png", dpi=150)
    plt.close()

    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title("Mean absolute SHAP value", fontweight="bold")
    plt.tight_layout()
    plt.savefig(assets / "shap_bar.png", dpi=150)
    plt.close()

    importances = pd.Series(np.abs(values).mean(axis=0), index=X_explain.columns)
    return importances.sort_values(ascending=False).round(4).to_dict()


# 3. MAIN --------------------------------------------------------------------
def main(out_dir: Path | str | None = None):
    ASSETS = Path(out_dir) if out_dir else globals()["ASSETS"]
    ASSETS.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    print("[1/7] Loading and cleaning")
    raw = pd.read_csv(ROOT / "survey_lung_cancer.csv")
    df = load_clean(ROOT / "survey_lung_cancer.csv")
    print(f"  raw rows: {len(raw)}  |  after duplicate removal: {len(df)}")
    print(f"  class balance: {df['LUNG_CANCER'].value_counts().to_dict()}")
    print(f"  missing values: {int(df.isna().sum().sum())}")

    plot_class_distribution(df, ASSETS / "eda_class.png")
    plot_symptom_count(df, ASSETS / "eda_symptom_count.png")

    X, y = df[FEATURES], df["LUNG_CANCER"]

    print("\n[2/7] Stratified split (70/15/15)")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits = make_splits(X, y)
    assert_disjoint_splits(*splits)
    # Development set = train + validation. All model selection below uses it;
    # the test split is never passed to any fit/CV/tuning call.
    X_dev, y_dev = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    split_summary = {
        "train": [int(len(X_train)), int(y_train.sum())],
        "validation": [int(len(X_val)), int(y_val.sum())],
        "test": [int(len(X_test)), int(y_test.sum())],
    }
    print(f"  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    print("\n[3/7] Comparing models with 10-fold CV on the development set (train+validation)")
    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "K-Nearest Neighbours": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=9, weights="distance")),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
    }
    comparison = {}
    for name, model in candidates.items():
        comparison[name] = cross_validate_model(model, X_dev, y_dev)
        print(f"  {name:<24} AUC={comparison[name]['roc_auc']['mean']:.3f} "
              f"± {comparison[name]['roc_auc']['std']:.3f}  "
              f"F1={comparison[name]['f1']['mean']:.3f}")
    save_model_comparison(comparison, ASSETS / "model_comparison.png")

    count_only = cross_validate_model(
        RandomForestClassifier(n_estimators=300, class_weight="balanced",
                               random_state=SEED), X_dev[["SYMPTOM_COUNT"]], y_dev)
    print(f"  symptom-count only        AUC={count_only['roc_auc']['mean']:.3f}")

    print("\n[4/7] Tuning the Random Forest on the training split")
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 3, 4, 6],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.7],
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        param_grid,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="roc_auc",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_params = {k: v for k, v in search.best_params_.items()}
    print(f"  best params: {best_params}  (CV AUC = {search.best_score_:.4f})")

    nested = nested_cv_auc(X_dev, y_dev)
    print(f"  nested CV (development-set tuned-RF estimate; fold variability only): "
          f"AUC={nested['roc_auc']['mean']:.3f} ± {nested['roc_auc']['std']:.3f}  "
          f"F1={nested['f1']['mean']:.3f} ± {nested['f1']['std']:.3f}")

    print("\n[5/7] Balancing ablation (10-fold CV on development set, resampling inside each fold)")
    rf = lambda **kwargs: RandomForestClassifier(
        n_estimators=search.best_params_["n_estimators"],
        max_depth=search.best_params_["max_depth"],
        min_samples_leaf=search.best_params_["min_samples_leaf"],
        max_features=search.best_params_["max_features"],
        random_state=SEED, n_jobs=-1, **kwargs)
    strategies = {
        "none": rf(),
        "class_weight=balanced": rf(class_weight="balanced"),
        "SMOTE": ImbPipeline([("smote", SMOTE(random_state=SEED)), ("model", rf())]),
    }
    ablation = {}
    for name, model in strategies.items():
        ablation[name] = cross_validate_model(model, X_dev, y_dev)
        print(f"  {name:<24} AUC={ablation[name]['roc_auc']['mean']:.3f} "
              f"F1={ablation[name]['f1']['mean']:.3f} "
              f"recall={ablation[name]['recall']['mean']:.3f}")

    print("\n[6/7] Calibration check on the validation split")
    winner = max(ablation, key=lambda name: ablation[name]["f1"]["mean"])
    print(f"  balancing strategy selected by CV F1: {winner}")

    if winner == "SMOTE":
        # raw model (used for SHAP) is fit on resampled training data; calibration
        # below goes through a pipeline so SMOTE runs inside each calibration fold.
        fit_X, fit_y = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
        final = rf()
    elif winner == "class_weight=balanced":
        fit_X, fit_y = X_train, y_train
        final = rf(class_weight="balanced")
    else:
        fit_X, fit_y = X_train, y_train
        final = rf()
    final.fit(fit_X, fit_y)

    calibration = {}
    calibrators = {}
    for method in ("isotonic", "sigmoid"):
        if winner == "SMOTE":
            base = ImbPipeline([("smote", SMOTE(random_state=SEED)), ("model", rf())])
            calibrated = CalibratedClassifierCV(base, cv=5, method=method)
            calibrated.fit(X_train, y_train)
        else:
            calibrated = CalibratedClassifierCV(clone(final), cv=5, method=method)
            calibrated.fit(fit_X, fit_y)
        calibrators[method] = calibrated
        calibration[method] = round(
            float(brier_score_loss(y_val, calibrated.predict_proba(X_val)[:, 1])), 4)

    raw_brier = round(float(brier_score_loss(y_val, final.predict_proba(X_val)[:, 1])), 4)
    calibration["raw"] = raw_brier
    print(f"  Brier scores (lower is better): {calibration}")

    best_method = min(calibration, key=calibration.get)
    final_model = final if best_method == "raw" else calibrators[best_method]
    print(f"  calibration chosen by validation Brier: {best_method}")

    curves = {}
    for name, model in (("raw", final), (best_method, final_model)):
        if name in curves:
            continue
        prob_true, prob_pred = calibration_curve(
            y_val, model.predict_proba(X_val)[:, 1], n_bins=5, strategy="quantile")
        curves[name] = (prob_true, prob_pred)
    save_calibration_plot(y_val, curves, ASSETS / "calibration.png")

    print("\n[6b/7] Repeated 5x5 stratified CV (descriptive fold variability)")
    if winner == "SMOTE":
        cv_base = ImbPipeline([("smote", SMOTE(random_state=SEED)), ("model", rf())])
    elif winner == "class_weight=balanced":
        cv_base = rf(class_weight="balanced")
    else:
        cv_base = rf()
    if best_method != "raw":
        cv_model = CalibratedClassifierCV(cv_base, cv=3, method=best_method)
    else:
        cv_model = cv_base
    repeated = cross_validate(
        cv_model, X_dev, y_dev,
        cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED),
        scoring=SCORING, n_jobs=-1,
    )
    repeated_cv = summarize_folds(
        {metric: repeated[f"test_{metric}"] for metric in SCORING},
        n_folds=len(repeated["test_accuracy"]),
    )
    for metric in ("roc_auc", "f1", "recall"):
        entry = repeated_cv[metric]
        print(f"  {metric:<8} {entry['mean']:.3f} ± {entry['std']:.3f} (fold variability; not a CI)")

    print("\n[7/7] Threshold tuning on validation, final evaluation on test")
    val_score = final_model.predict_proba(X_val)[:, 1]
    thresholds = tune_thresholds(y_val, val_score)
    print(f"  thresholds from validation: {thresholds}")

    test_score = final_model.predict_proba(X_test)[:, 1]
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_score = dummy.predict_proba(X_test)[:, 1]
    test_boot = bootstrap_ci(y_test, test_score, thresholds["best_f1"])
    cost_summary = cost_analysis(
        y_val, val_score, thresholds["best_f1"], ASSETS / "cost_curve.png")
    test_errors = analyze_errors(X_test, y_test, test_score, thresholds["best_f1"])
    val_errors = analyze_errors(X_val, y_val, val_score, thresholds["best_f1"])
    error_analysis = {
        "threshold": thresholds["best_f1"],
        "test_total": int(len(y_test)),
        "test_errors": len(test_errors),
        "false_positives": int(sum(e["error_type"] == "False positive" for e in test_errors)),
        "false_negatives": int(sum(e["error_type"] == "False negative" for e in test_errors)),
        "test_cases": test_errors,
        "validation_total": int(len(y_val)),
        "validation_errors": len(val_errors),
        "validation_cases": val_errors,
    }

    metrics = {
        "dataset": {
            "raw_rows": int(len(raw)),
            "clean_rows": int(len(df)),
            "features": FEATURES,
            "class_balance": {str(k): int(v) for k, v in y.value_counts().items()},
            "splits": split_summary,
        },
        "baseline_dummy_accuracy": round(float(accuracy_score(
            y_test, dummy.predict(X_test))), 4),
        "model_comparison_cv": comparison,
        "count_only_cv": count_only,
        "nested_cv_dev": nested,
        "model_selection_data": "train+validation only; test split used once for final evaluation",
        "best_params": best_params,
        "balancing_ablation_cv": ablation,
        "balancing_strategy_selected": winner,
        "brier_validation": calibration,
        "calibration_selected": best_method,
        "repeated_cv_5x5": repeated_cv,
        "thresholds_from_validation": thresholds,
        "test_at_0.5": binary_metrics(y_test, test_score, 0.5),
        "test_at_best_f1": binary_metrics(y_test, test_score, thresholds["best_f1"]),
        "test_at_recall_95": binary_metrics(y_test, test_score, thresholds["recall_95"]),
        "test_bootstrap_ci": test_boot,
        "cost_analysis": cost_summary,
        "error_analysis": error_analysis,
        "dummy_test": binary_metrics(y_test, dummy_score, 0.5),
    }

    print("\n  Test set (threshold tuned on validation):")
    print(json.dumps(metrics["test_at_best_f1"], indent=2))

    save_confusion_matrix(y_test, test_score, thresholds["best_f1"], ASSETS / "cm.png")
    save_curves(y_test, test_score, ASSETS / "roc_pr.png")

    print("\nBuilding SHAP explanations on the test patients")
    metrics["shap_importance"] = explain_with_shap(final, X_train, X_test, ASSETS)

    joblib.dump(final_model, ASSETS / "model.pkl")
    joblib.dump(final, ASSETS / "raw_model.pkl")
    joblib.dump(FEATURES, ASSETS / "feature_names.pkl")
    joblib.dump(SYMPTOMS, ASSETS / "symptom_cols.pkl")
    (ASSETS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nDone. Artifacts in {ASSETS}")
    print(f"  calibration: {best_method} | "
          f"best-F1 threshold {thresholds['best_f1']} | "
          f"recall@95% threshold {thresholds['recall_95']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=None,
                        help="where to write model/metrics/figures (default: assets/)")
    main(parser.parse_args().out_dir)
