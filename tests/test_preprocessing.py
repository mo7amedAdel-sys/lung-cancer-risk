"""Preprocessing and split tests (no model training)."""
import numpy as np
import pandas as pd
import pytest

import train_model as tm

CSV = tm.ROOT / "survey_lung_cancer.csv"


@pytest.fixture(scope="module")
def df():
    return tm.load_clean(CSV)


def test_duplicates_removed_and_no_missing(df):
    raw = pd.read_csv(CSV)
    assert len(raw) == 309 and len(df) == 276
    assert not df.duplicated().any()
    assert int(df.isna().sum().sum()) == 0


def test_columns_renamed_and_features_present(df):
    assert all(" " not in c for c in df.columns)
    assert set(tm.FEATURES) <= set(df.columns)
    assert tm.FEATURES == tm.BASE_FEATURES + ["SYMPTOM_COUNT"]


def test_binary_encoding(df):
    for col in ["GENDER", "LUNG_CANCER", *tm.SYMPTOMS]:
        assert set(df[col].unique()) <= {0, 1}, col


def test_symptom_count_is_sum_of_symptoms(df):
    assert (df["SYMPTOM_COUNT"] == df[tm.SYMPTOMS].sum(axis=1)).all()
    assert df["SYMPTOM_COUNT"].between(0, 13).all()


def test_splits_sizes_stratified_and_disjoint(df):
    X, y = df[tm.FEATURES], df["LUNG_CANCER"]
    train, val, test = tm.make_splits(X, y)
    assert [len(p[0]) for p in (train, val, test)] == [193, 41, 42]
    assert len(train[0]) + len(val[0]) + len(test[0]) == len(X)
    tm.assert_disjoint_splits(train, val, test)
    base_rate = y.mean()
    for _, part_y in (train, val, test):
        assert abs(part_y.mean() - base_rate) < 0.03  # stratified


def test_splits_are_deterministic(df):
    X, y = df[tm.FEATURES], df["LUNG_CANCER"]
    a = tm.make_splits(X, y)[2][0].index
    b = tm.make_splits(X, y)[2][0].index
    assert list(a) == list(b)


def test_overlap_detector_raises(df):
    X, y = df[tm.FEATURES], df["LUNG_CANCER"]
    train, val, _ = tm.make_splits(X, y)
    with pytest.raises(AssertionError):
        tm.assert_disjoint_splits(train, (train[0].iloc[:5], train[1].iloc[:5]))
