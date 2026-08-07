from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import RANDOM_SEED
from .data import MODEL_EXCLUDED_IDENTIFIERS, TARGET_COLUMNS, feature_columns


def data_quality_audit(df: pd.DataFrame) -> dict:
    """Profile the modelling table for leakage, grain, coverage, and label risks."""
    features = feature_columns()
    key_cols = ["case_id", "variety_id"]
    duplicate_keys = int(df.duplicated(key_cols, keep=False).sum())

    # Quantify the flaw in ordinary row-level CV: candidate rows belonging to a single farmer
    # case appear in both training and test in nearly every fold.
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    overlap_rates = []
    for train_idx, test_idx in splitter.split(df[features], df["is_suitable"]):
        train_cases = set(df.iloc[train_idx]["case_id"].astype(str))
        test_cases = set(df.iloc[test_idx]["case_id"].astype(str))
        overlap_rates.append(len(train_cases.intersection(test_cases)) / max(1, len(test_cases)))

    missing = df[features].isna().mean().sort_values(ascending=False)
    high_missing = {
        column: float(rate)
        for column, rate in missing.items()
        if rate >= 0.25
    }
    case_has_suitable = df.groupby("case_id")["is_suitable"].max()
    district_positive = df.groupby("district")["is_suitable"].agg(["mean", "nunique"])
    crop_positive = df.groupby("crop")["is_suitable"].mean().sort_values().to_dict()
    season_positive = df.groupby("season")["is_suitable"].mean().sort_index().to_dict()

    return {
        "dataset": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "cases": int(df["case_id"].nunique()),
            "districts": int(df["district"].nunique()),
            "zones": int(df["agro_ecological_zone"].nunique()),
            "seasons": int(df["season"].nunique()),
            "crops": int(df["crop"].nunique()),
            "varieties": int(df["variety_id"].nunique()),
            "positive_rate": float(df["is_suitable"].mean()),
        },
        "grain": {
            "expected_key": key_cols,
            "duplicate_key_rows": duplicate_keys,
            "rows_per_case_min": int(df.groupby("case_id").size().min()),
            "rows_per_case_median": float(df.groupby("case_id").size().median()),
            "rows_per_case_max": int(df.groupby("case_id").size().max()),
        },
        "leakage": {
            "direct_target_columns_in_features": sorted(set(TARGET_COLUMNS).intersection(features)),
            "excluded_identifiers": MODEL_EXCLUDED_IDENTIFIERS,
            "mean_case_overlap_in_ordinary_row_cv": float(np.mean(overlap_rates)),
            "case_overlap_by_fold": [float(value) for value in overlap_rates],
            "risk": "high" if np.mean(overlap_rates) > 0.1 else "low",
            "mitigation": "Use case-grouped folds for tuning/model comparison and grouped district/zone/season folds for generalization.",
        },
        "coverage": {
            "eligible_cases": int(case_has_suitable.sum()),
            "eligible_case_rate": float(case_has_suitable.mean()),
            "single_class_districts": int((district_positive["nunique"] == 1).sum()),
            "high_missing_feature_rates": high_missing,
            "positive_rate_by_crop": {key: float(value) for key, value in crop_positive.items()},
            "positive_rate_by_season": {key: float(value) for key, value in season_positive.items()},
        },
        "label_governance": {
            "label_type": "synthetic proxy",
            "construction": "65% observed within-crop yield percentile plus 35% agronomic compatibility score",
            "field_trial_outcomes_available": False,
            "claim_limit": "Results establish prototype feasibility, not field effectiveness or causal yield improvement.",
        },
    }
