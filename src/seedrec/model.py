from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import MODELS_DIR, RANDOM_SEED
from .data import feature_columns

MAX_FEATURE_MISSING_RATE = 0.80


@dataclass
class TrainingResult:
    pipeline: Pipeline
    metrics: dict
    model_name: str


def _xgboost_classifier(**overrides):
    try:
        from xgboost import XGBClassifier

        params = dict(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            gamma=0.1,
            reg_lambda=5.0,
            reg_alpha=0.1,
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_SEED,
        )
        params.update(overrides)
        return XGBClassifier(**params)
    except Exception:
        return None


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    features = [col for col in feature_columns() if float(df[col].isna().mean()) <= MAX_FEATURE_MISSING_RATE]
    categorical = [col for col in features if not is_numeric_dtype(df[col])]
    numeric = [col for col in features if col not in categorical]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), numeric),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ]
    )


def candidate_models() -> dict:
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=5.0,
            early_stopping=True,
            random_state=RANDOM_SEED,
        ),
    }
    xgb = _xgboost_classifier()
    if xgb is not None:
        models["xgboost"] = xgb
    return models


def _tune_xgboost(preprocessor: ColumnTransformer, x: pd.DataFrame, y: pd.Series, groups: pd.Series):
    """Tune XGBoost without placing rows from one farmer case in opposing folds."""
    base = _xgboost_classifier()
    if base is None:
        return None, {}
    pipe = Pipeline([("preprocess", clone(preprocessor)), ("model", base)])
    param_dist = {
        "model__n_estimators": [200, 300, 400],
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.03, 0.05, 0.08],
        "model__subsample": [0.7, 0.8, 0.9],
        "model__colsample_bytree": [0.7, 0.8, 0.9],
        "model__min_child_weight": [3, 5, 8],
        "model__gamma": [0.0, 0.1, 0.3],
        "model__reg_lambda": [2.0, 5.0, 10.0],
        "model__reg_alpha": [0.0, 0.1, 0.5],
    }
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    search = RandomizedSearchCV(
        pipe,
        param_dist,
        n_iter=16,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x, y, groups=groups)
    tuned = search.best_estimator_.named_steps["model"]
    best_params = {key.replace("model__", ""): value for key, value in search.best_params_.items()}
    return tuned, best_params


def _model_scores(fitted: Pipeline, x: pd.DataFrame) -> np.ndarray:
    model = fitted.named_steps["model"]
    if hasattr(model, "predict_proba"):
        return fitted.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        scores = fitted.decision_function(x)
        return 1.0 / (1.0 + np.exp(-scores))
    return fitted.predict(x).astype(float)


def _best_threshold_metrics(y_true: pd.Series, scores: np.ndarray) -> dict:
    thresholds = np.linspace(0.05, 0.95, 19)
    best_metrics = None

    for threshold in thresholds:
        pred = (scores >= threshold).astype(int)
        metrics = {
            "decision_threshold": float(threshold),
            "accuracy": accuracy_score(y_true, pred),
            "balanced_accuracy": _balanced_accuracy_no_warning(y_true.to_numpy(), pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
        }
        if best_metrics is None or (
            metrics["balanced_accuracy"],
            metrics["f1"],
            metrics["accuracy"],
        ) > (
            best_metrics["balanced_accuracy"],
            best_metrics["f1"],
            best_metrics["accuracy"],
        ):
            best_metrics = metrics

    return best_metrics


def _group_splits(
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    *,
    n_splits: int = 5,
    stratified: bool = False,
) -> list[tuple[np.ndarray, np.ndarray]]:
    group_values = pd.Series(groups).astype(str).to_numpy()
    splits = min(n_splits, len(np.unique(group_values)))
    if splits < 2:
        raise ValueError("At least two distinct groups are required for grouped validation")
    if stratified:
        splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=RANDOM_SEED)
        return list(splitter.split(x, y, group_values))
    splitter = GroupKFold(n_splits=splits)
    return list(splitter.split(x, y, group_values))


def _cross_validated_scores(
    pipe: Pipeline,
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    *,
    n_splits: int = 5,
    stratified: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    splits = _group_splits(x, y, groups, n_splits=n_splits, stratified=stratified)
    fold_scores = []
    oof_scores = np.empty(len(y), dtype=float)
    group_values = pd.Series(groups).astype(str).to_numpy()
    for train_idx, test_idx in splits:
        if set(group_values[train_idx]).intersection(group_values[test_idx]):
            raise AssertionError("Grouped validation leaked a group between train and test")
        fitted = clone(pipe)
        fitted.fit(x.iloc[train_idx], y.iloc[train_idx])
        scores = _model_scores(fitted, x.iloc[test_idx])
        oof_scores[test_idx] = scores
        pred = (scores >= 0.5).astype(int)
        fold = {
            "accuracy": accuracy_score(y.iloc[test_idx], pred),
            "balanced_accuracy": _balanced_accuracy_no_warning(y.iloc[test_idx].to_numpy(), pred),
            "precision": precision_score(y.iloc[test_idx], pred, zero_division=0),
            "recall": recall_score(y.iloc[test_idx], pred, zero_division=0),
            "f1": f1_score(y.iloc[test_idx], pred, zero_division=0),
            "roc_auc": np.nan,
        }
        if y.iloc[test_idx].nunique() > 1 and not np.allclose(scores, scores[0]):
            fold["roc_auc"] = roc_auc_score(y.iloc[test_idx], scores)
        fold_scores.append(fold)

    return oof_scores, fold_scores


def _evaluate_pipeline(
    pipe: Pipeline,
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    *,
    n_splits: int = 5,
    stratified: bool = False,
) -> dict:
    oof_scores, fold_scores = _cross_validated_scores(
        pipe,
        x,
        y,
        groups,
        n_splits=n_splits,
        stratified=stratified,
    )

    tuned = _best_threshold_metrics(y, oof_scores)
    metrics = {metric: float(np.nanmean([fold[metric] for fold in fold_scores])) for metric in fold_scores[0]}
    metrics["decision_threshold"] = tuned["decision_threshold"]
    metrics["threshold_tuned_metrics"] = {
        key: float(value) for key, value in tuned.items() if key != "decision_threshold"
    }
    metrics["brier_score"] = float(brier_score_loss(y, oof_scores))
    metrics["folds"] = int(len(fold_scores))
    metrics["groups"] = int(pd.Series(groups).nunique())
    metrics["group_overlap"] = 0
    for metric in ("accuracy", "balanced_accuracy", "f1", "roc_auc"):
        metrics[f"{metric}_std"] = float(np.nanstd([fold[metric] for fold in fold_scores], ddof=1))
    return metrics


def _balanced_accuracy_no_warning(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for label in (0, 1):
        mask = y_true == label
        if mask.any():
            recalls.append(float((y_pred[mask] == label).mean()))
    return float(np.mean(recalls)) if recalls else np.nan


def _selection_score(metrics: dict) -> float:
    """Robust composite that does not reward the majority class only (proposal sec. 3.8)."""
    auc = metrics.get("roc_auc")
    auc = 0.5 if auc is None or np.isnan(auc) else auc
    return float(np.mean([auc, metrics.get("balanced_accuracy", 0.0), metrics.get("f1", 0.0)]))


def _generalization_score(metrics_by_context: dict) -> float:
    return float(np.mean([_selection_score(metrics) for metrics in metrics_by_context.values()]))


def _select_best(results: dict) -> str:
    """Select by grouped-validation evidence, with a simpler-model tie break."""
    scores = {name: _generalization_score(contexts) for name, contexts in results.items()}
    best = max(scores.values())
    near = [name for name, score in scores.items() if best - score <= 5e-3]
    for preferred in ("logistic_regression", "hist_gradient_boosting", "random_forest", "extra_trees", "xgboost"):
        if preferred in near:
            return preferred
    return max(scores, key=scores.get)


def _calibration_assessment(
    estimator,
    preprocessor: ColumnTransformer,
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> dict:
    """Cross-fit calibration mappings on leakage-safe case-group OOF scores."""
    out = {"brier_uncalibrated": None, "brier_isotonic": None, "brier_sigmoid": None, "applied": "none"}
    try:
        uncal = Pipeline([("preprocess", clone(preprocessor)), ("model", clone(estimator))])
        base_scores, _ = _cross_validated_scores(uncal, x, y, groups, stratified=True)
        out["brier_uncalibrated"] = float(brier_score_loss(y, base_scores))
        calibration_splits = _group_splits(x, y, groups, stratified=True)
        for method in ("isotonic", "sigmoid"):
            calibrated_scores = np.empty(len(y), dtype=float)
            for train_idx, test_idx in calibration_splits:
                if method == "isotonic":
                    calibrator = IsotonicRegression(out_of_bounds="clip")
                    calibrator.fit(base_scores[train_idx], y.iloc[train_idx])
                    calibrated_scores[test_idx] = calibrator.predict(base_scores[test_idx])
                else:
                    calibrator = LogisticRegression(random_state=RANDOM_SEED)
                    calibrator.fit(base_scores[train_idx].reshape(-1, 1), y.iloc[train_idx])
                    calibrated_scores[test_idx] = calibrator.predict_proba(base_scores[test_idx].reshape(-1, 1))[:, 1]
            out[f"brier_{method}"] = float(brier_score_loss(y, calibrated_scores))
    except Exception:
        return out

    options = {
        "none": out["brier_uncalibrated"],
        "isotonic": out["brier_isotonic"],
        "sigmoid": out["brier_sigmoid"],
    }
    options = {key: value for key, value in options.items() if value is not None}
    if options:
        best_method = min(options, key=options.get)
        if best_method != "none" and options[best_method] < options["none"] - 1e-4:
            out["applied"] = best_method
    return out


def train_best_model(df: pd.DataFrame) -> TrainingResult:
    x = df[feature_columns()]
    y = df["is_suitable"]

    preprocessor = build_preprocessor(df)
    models = candidate_models()

    case_groups = df["case_id"].astype(str)

    # Hyperparameter search is grouped by farmer case, preventing candidate varieties from the
    # same case appearing on both sides of a tuning fold.
    tuned_xgb, xgb_params = _tune_xgboost(preprocessor, x, y, case_groups)
    if tuned_xgb is not None:
        models["xgboost"] = tuned_xgb

    validation_groups = {
        "case_group_cv": (case_groups, True, 5),
        "leave_district_out": (df["district"].astype(str), False, 5),
        "leave_zone_out": (df["agro_ecological_zone"].astype(str), False, 5),
        "hold_out_season": (df["season"].astype(str).str.split("_", n=1).str[0], False, 2),
    }
    results = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", clone(preprocessor)), ("model", estimator)])
        results[name] = {
            context: _evaluate_pipeline(
                pipe,
                x,
                y,
                groups,
                n_splits=n_splits,
                stratified=stratified,
            )
            for context, (groups, stratified, n_splits) in validation_groups.items()
        }

    best_name = _select_best(results)
    best_estimator = clone(models[best_name])
    case_metrics = results[best_name]["case_group_cv"]

    calibration = _calibration_assessment(best_estimator, preprocessor, x, y, case_groups)

    # Apply calibration only when it improves the Brier score; otherwise keep the sharp,
    # ranking-friendly, SHAP-friendly base estimator as the final "model" step.
    if calibration.get("applied", "none") != "none":
        calibration_cv = _group_splits(x, y, case_groups, stratified=True)
        final_model = CalibratedClassifierCV(clone(best_estimator), cv=calibration_cv, method=calibration["applied"])
    else:
        final_model = clone(best_estimator)
    final_pipeline = Pipeline([("preprocess", clone(preprocessor)), ("model", final_model)])
    final_pipeline.fit(x, y)

    metrics = {
        "selected_model": best_name,
        "selection_score": _generalization_score(results[best_name]),
        "selection_basis": "mean composite across case-, district-, zone-, and season-grouped validation",
        "decision_threshold": case_metrics["decision_threshold"],
        "calibration": calibration,
        "xgboost_best_params": xgb_params,
        "model_comparison": {name: contexts["case_group_cv"] for name, contexts in results.items()},
        "generalization_model_comparison": results,
        "generalization_selection_scores": {name: _generalization_score(contexts) for name, contexts in results.items()},
        "overfitting_controls": {
            "case_grouped_tuning": True,
            "case_grouped_model_comparison": True,
            "spatial_and_temporal_selection": True,
            "excluded_identifiers": ["district", "season"],
            "ground_truth_ranking_tie_break": False,
            "maximum_feature_missing_rate": MAX_FEATURE_MISSING_RATE,
        },
        "feature_policy": {
            "candidate_features": int(len(feature_columns())),
            "selected_features": [
                col for col in feature_columns() if float(df[col].isna().mean()) <= MAX_FEATURE_MISSING_RATE
            ],
            "dropped_sparse_features": [
                col for col in feature_columns() if float(df[col].isna().mean()) > MAX_FEATURE_MISSING_RATE
            ],
        },
        "training_rows": int(len(df)),
        "training_cases": int(df["case_id"].nunique()),
        "positive_rate": float(y.mean()),
    }
    return TrainingResult(final_pipeline, metrics, best_name)


def save_model(result: TrainingResult, path=MODELS_DIR / "seedrec_pipeline.joblib") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.pipeline, path)


def load_model(path=MODELS_DIR / "seedrec_pipeline.joblib") -> Pipeline:
    return joblib.load(path)


def predict_suitability(pipe: Pipeline, rows: pd.DataFrame) -> np.ndarray:
    x = rows[feature_columns()]
    if hasattr(pipe.named_steps["model"], "predict_proba"):
        return pipe.predict_proba(x)[:, 1]
    return pipe.predict(x)
