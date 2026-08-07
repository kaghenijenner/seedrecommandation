"""Spatial and temporal (grouped) cross-validation.

The proposal (sec. 3.6.4, 3.8) warns that random splits overstate performance when
agro-ecological observations are spatially or temporally autocorrelated. These helpers
re-estimate predictive performance with grouped folds so the honest generalization gap is
visible next to the optimistic random-CV numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from .data import feature_columns
from .evaluate import ranking_metrics_at_ks
from .model import build_preprocessor, candidate_models


def _season_year(series: pd.Series) -> pd.Series:
    return series.astype(str).str.split("_", n=1).str[0]


def _group_values(df: pd.DataFrame, group_col: str) -> pd.Series:
    if group_col == "season_year":
        return _season_year(df["season"])
    return df[group_col].astype(str)


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = [float((y_pred[y_true == label] == label).mean()) for label in (0, 1) if (y_true == label).any()]
    return float(np.mean(recalls)) if recalls else np.nan


def grouped_oof_predictions(
    df: pd.DataFrame,
    group_col: str,
    model_name: str = "xgboost",
    n_splits: int = 5,
    model_params: dict | None = None,
) -> np.ndarray:
    """Return row-aligned probabilities with every requested group held out in turn."""
    x = df[feature_columns()]
    y = df["is_suitable"].to_numpy()
    groups = _group_values(df, group_col).to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError(f"{group_col} has too few groups for grouped validation")

    models = candidate_models()
    if model_name not in models:
        raise ValueError(f"Unknown model {model_name!r}; choose from {sorted(models)}")
    estimator = clone(models[model_name])
    if model_params:
        estimator.set_params(**model_params)
    pipe = Pipeline([("preprocess", build_preprocessor(df)), ("model", estimator)])

    oof = np.full(len(y), np.nan, dtype=float)
    gkf = GroupKFold(n_splits=min(n_splits, len(unique_groups)))
    for train_idx, test_idx in gkf.split(x, y, groups):
        if set(groups[train_idx]).intersection(groups[test_idx]):
            raise AssertionError(f"{group_col} leaked between grouped folds")
        fitted = clone(pipe)
        fitted.fit(x.iloc[train_idx], pd.Series(y[train_idx]))
        model = fitted.named_steps["model"]
        if hasattr(model, "predict_proba"):
            oof[test_idx] = fitted.predict_proba(x.iloc[test_idx])[:, 1]
        else:
            oof[test_idx] = fitted.predict(x.iloc[test_idx]).astype(float)
    return oof


def _ranking_from_scores(df: pd.DataFrame, scores: np.ndarray) -> dict:
    ranked = df[["case_id", "variety_name", "suitability_class", "is_suitable", "available"]].copy()
    ranked["model_probability"] = scores
    ranked["availability_penalty"] = ranked["available"].map({"yes": 0.0, "unknown": 0.05, "no": 0.12}).fillna(0.05)
    ranked["recommendation_score"] = (ranked["model_probability"] - ranked["availability_penalty"]).clip(0, 1)
    ranked = ranked.sort_values(
        ["case_id", "recommendation_score", "model_probability", "variety_name"],
        ascending=[True, False, False, True],
        kind="stable",
    )
    ranked["rank"] = ranked.groupby("case_id").cumcount() + 1
    return ranking_metrics_at_ks(ranked, ks=(3, 5))


def grouped_cv_metrics(
    df: pd.DataFrame,
    group_col: str,
    model_name: str = "xgboost",
    n_splits: int = 5,
    model_params: dict | None = None,
    decision_threshold: float = 0.5,
) -> dict:
    """Out-of-fold metrics using GroupKFold so whole groups are held out together.

    ``group_col`` may be any column (e.g. ``agro_ecological_zone`` or ``district``) or the
    special value ``"season_year"`` for hold-out-season validation.
    """
    y = df["is_suitable"].to_numpy()
    groups = _group_values(df, group_col).to_numpy()

    n_groups = len(np.unique(groups))
    if n_groups < 2:
        return {"group_col": group_col, "n_groups": int(n_groups), "note": "too few groups for grouped CV"}
    splits = min(n_splits, n_groups)

    oof = grouped_oof_predictions(df, group_col, model_name, splits, model_params)

    mask = ~np.isnan(oof)
    pred = (oof[mask] >= decision_threshold).astype(int)
    y_eval = y[mask]
    auc = float(roc_auc_score(y_eval, oof[mask])) if len(np.unique(y_eval)) > 1 else None
    return {
        "group_col": group_col,
        "n_groups": int(n_groups),
        "folds": int(splits),
        "model": model_name,
        "decision_threshold": float(decision_threshold),
        "accuracy": float(accuracy_score(y_eval, pred)),
        "balanced_accuracy": _balanced_accuracy(y_eval, pred),
        "precision": float(precision_score(y_eval, pred, zero_division=0)),
        "recall": float(recall_score(y_eval, pred, zero_division=0)),
        "f1": float(f1_score(y_eval, pred, zero_division=0)),
        "roc_auc": auc,
        "brier_score": float(brier_score_loss(y_eval, oof[mask])),
        "group_overlap": 0,
        "ranking": _ranking_from_scores(df.loc[mask].reset_index(drop=True), oof[mask]),
    }


def row_cv_metrics(
    df: pd.DataFrame,
    model_name: str,
    model_params: dict | None = None,
    decision_threshold: float = 0.5,
    n_splits: int = 5,
) -> dict:
    """Deliberately optimistic row CV retained only to quantify the leakage gap."""
    x = df[feature_columns()]
    y = df["is_suitable"].to_numpy()
    models = candidate_models()
    estimator = clone(models[model_name])
    if model_params:
        estimator.set_params(**model_params)
    pipe = Pipeline([("preprocess", build_preprocessor(df)), ("model", estimator)])
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = np.full(len(df), np.nan, dtype=float)
    overlap_rates = []
    for train_idx, test_idx in splitter.split(x, y):
        train_cases = set(df.iloc[train_idx]["case_id"].astype(str))
        test_cases = set(df.iloc[test_idx]["case_id"].astype(str))
        overlap_rates.append(len(train_cases.intersection(test_cases)) / max(1, len(test_cases)))
        fitted = clone(pipe)
        fitted.fit(x.iloc[train_idx], pd.Series(y[train_idx]))
        scores[test_idx] = fitted.predict_proba(x.iloc[test_idx])[:, 1]
    predicted = (scores >= decision_threshold).astype(int)
    return {
        "method": "row-level stratified CV (optimistic diagnostic only)",
        "folds": int(n_splits),
        "model": model_name,
        "decision_threshold": float(decision_threshold),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": _balanced_accuracy(y, predicted),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier_score": float(brier_score_loss(y, scores)),
        "mean_case_overlap": float(np.mean(overlap_rates)),
        "ranking": _ranking_from_scores(df.reset_index(drop=True), scores),
    }


def all_grouped_metrics(
    df: pd.DataFrame,
    model_name: str = "xgboost",
    model_params: dict | None = None,
    decision_threshold: float = 0.5,
) -> dict:
    """Leave-zone-out, leave-district-out, and hold-out-season validation in one call."""
    return {
        "leave_zone_out": grouped_cv_metrics(
            df, "agro_ecological_zone", model_name, model_params=model_params, decision_threshold=decision_threshold
        ),
        "leave_district_out": grouped_cv_metrics(
            df, "district", model_name, model_params=model_params, decision_threshold=decision_threshold
        ),
        "hold_out_season": grouped_cv_metrics(
            df, "season_year", model_name, model_params=model_params, decision_threshold=decision_threshold
        ),
    }
