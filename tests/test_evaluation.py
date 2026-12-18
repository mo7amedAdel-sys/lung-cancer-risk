"""Evaluation-procedure tests, including checks on the deployed model artifacts."""
import ast
import json
import re
import textwrap

import joblib
import numpy as np
import pytest

import train_model as tm

ASSETS = tm.ASSETS


def test_binary_metrics_known_values():
    y = np.array([1, 1, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.4, 0.6, 0.2, 0.1])
    m = tm.binary_metrics(y, s, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert m["specificity"] == pytest.approx(2 / 3, abs=1e-3)
    assert m["roc_auc"] == pytest.approx(8 / 9, abs=1e-3)


def test_threshold_is_derived_only_from_the_scores_it_is_given():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.45, 0.4, 0.6, 0.7, 0.8, 0.9])
    a = tm.tune_thresholds(y, s)
    assert a == tm.tune_thresholds(y.copy(), s.copy())
    assert 0 < a["best_f1"] < 1


def test_summarize_folds_reports_descriptive_variability_not_naive_ci():
    out = tm.summarize_folds({"f1": [0.9, 0.95, 0.92, 0.97, 0.93]}, n_folds=5)["f1"]
    assert out["mean"] == pytest.approx(0.934)
    assert out["std"] > 0
    assert "ci95" not in out


def test_nested_cv_runs_and_is_a_probability_like_score():
    rng = np.random.default_rng(0)
    import pandas as pd
    X = pd.DataFrame(rng.integers(0, 2, size=(80, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + X["b"] >= 1).astype(int))
    out = tm.nested_cv_auc(X, y, n_outer=3, n_inner=2)
    assert 0.5 <= out["roc_auc"]["mean"] <= 1.0


def test_model_selection_code_never_touches_the_test_split():
    """Static guard: before the final-evaluation step, X_test/y_test may only be created by the split."""
    source = textwrap.dedent(open(tm.__file__, encoding="utf-8").read())
    main_src = ast.get_source_segment(source, next(
        n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "main"))
    before_final = main_src.split("[7/7]")[0]
    offending = [ln.strip() for ln in before_final.splitlines()
                 if re.search(r"\b(X_test|y_test)\b", ln) and "make_splits" not in ln
                 and "split_summary" not in ln and '"test"' not in ln
                 and not ln.strip().startswith("print(")]  # size printouts are harmless
    assert offending == [], f"test split used during model selection: {offending}"


# --- deployed artifacts ------------------------------------------------------
@pytest.fixture(scope="module")
def deployed():
    df = tm.load_clean(tm.ROOT / "survey_lung_cancer.csv")
    X, y = df[tm.FEATURES], df["LUNG_CANCER"]
    return (tm.make_splits(X, y), joblib.load(ASSETS / "model.pkl"),
            json.loads((ASSETS / "metrics.json").read_text(encoding="utf-8")))


def test_split_sizes_match_saved_metrics(deployed):
    (train, val, test), _, metrics = deployed
    saved = metrics["dataset"]["splits"]
    assert saved["train"] == [len(train[0]), int(train[1].sum())]
    assert saved["validation"] == [len(val[0]), int(val[1].sum())]
    assert saved["test"] == [len(test[0]), int(test[1].sum())]


def test_saved_threshold_comes_from_validation(deployed):
    (_, (X_val, y_val), _), model, metrics = deployed
    recomputed = tm.tune_thresholds(y_val, model.predict_proba(X_val)[:, 1])
    assert recomputed == metrics["thresholds_from_validation"]


def test_saved_test_metrics_reproduce_from_the_deployed_model(deployed):
    (_, _, (X_test, y_test)), model, metrics = deployed
    thr = metrics["thresholds_from_validation"]["best_f1"]
    got = tm.binary_metrics(y_test, model.predict_proba(X_test)[:, 1], thr)
    assert got == metrics["test_at_best_f1"]
