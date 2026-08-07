from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .config import DATA_PROCESSED, REPORTS_DIR
from .data import feature_columns
from .evaluate import ranking_metrics_at_ks
from .explain import agronomic_drivers, explanation_sentence
from .model import build_preprocessor, candidate_models


@dataclass
class SeenDistrictResult:
    metrics: dict
    recommendations: pd.DataFrame


def _classification_metrics(rows: pd.DataFrame, threshold: float) -> dict:
    y_true = rows["is_suitable"].astype(int).to_numpy()
    scores = rows["model_probability"].astype(float).to_numpy()
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    class_recalls = [float((predicted[y_true == label] == label).mean()) for label in (0, 1) if (y_true == label).any()]
    return {
        "rows": int(len(rows)),
        "cases": int(rows["case_id"].nunique()),
        "positive_rate": float(y_true.mean()),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(np.mean(class_recalls)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else None,
        "brier_score": float(brier_score_loss(y_true, scores)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def _ranking_metrics(rows: pd.DataFrame) -> dict:
    ranked = rows.copy()
    ranked["rank"] = ranked.groupby("case_id").cumcount() + 1
    metrics = ranking_metrics_at_ks(ranked, ks=(3, 5))
    case_results = []
    for _, case in ranked.groupby("case_id", sort=False):
        has_suitable = bool(case["is_suitable"].any())
        case_results.append(
            {
                "has_suitable": has_suitable,
                "top_1_hit": bool(case.head(1)["is_suitable"].any()),
                "top_3_hit": bool(case.head(3)["is_suitable"].any()),
            }
        )
    cases = pd.DataFrame(case_results)
    eligible = cases[cases["has_suitable"]]
    metrics.update(
        {
            "eligible_cases": int(len(eligible)),
            "top_1_hit_rate_eligible_cases": float(eligible["top_1_hit"].mean()) if len(eligible) else None,
            "top_3_hit_rate_eligible_cases": float(eligible["top_3_hit"].mean()) if len(eligible) else None,
        }
    )
    return metrics


def evaluate_seen_districts(
    df: pd.DataFrame,
    districts: list[str],
    *,
    test_season: str,
    model_name: str,
    model_params: dict | None,
    decision_threshold: float,
) -> SeenDistrictResult:
    """Hold out one season while keeping each evaluated district in training."""
    unknown = sorted(set(districts).difference(df["district"].dropna().unique()))
    if unknown:
        raise ValueError(f"Unknown districts: {unknown}")
    if len(set(districts)) != len(districts):
        raise ValueError("Districts must be unique")

    test_mask = df["district"].isin(districts) & df["season"].eq(test_season)
    train = df.loc[~test_mask].copy().reset_index(drop=True)
    rows = df.loc[test_mask].copy().reset_index(drop=True)
    if train.empty or rows.empty:
        raise ValueError("No evaluation rows were selected")
    missing_training_districts = sorted(set(districts).difference(train["district"].unique()))
    if missing_training_districts:
        raise ValueError(f"Districts are not represented in training: {missing_training_districts}")

    models = candidate_models()
    if model_name not in models:
        raise ValueError(f"Model {model_name!r} is unavailable; choose from {sorted(models)}")
    estimator = clone(models[model_name])
    if model_params:
        estimator.set_params(**model_params)

    pipeline = Pipeline([("preprocess", build_preprocessor(train)), ("model", estimator)])
    pipeline.fit(train[feature_columns()], train["is_suitable"])
    rows["model_probability"] = pipeline.predict_proba(rows[feature_columns()])[:, 1]
    rows["availability_penalty"] = rows["available"].map({"yes": 0.0, "unknown": 0.05, "no": 0.12}).fillna(0.05)
    rows["recommendation_score"] = (rows["model_probability"] - rows["availability_penalty"]).clip(0, 1)

    # Rank only by model outputs and stable identifiers; never use the outcome as a tie-breaker.
    ranked = rows.sort_values(
        ["district", "case_id", "recommendation_score", "model_probability", "variety_name"],
        ascending=[True, True, False, False, True],
        kind="stable",
    ).reset_index(drop=True)

    per_district = {}
    for district, district_rows in ranked.groupby("district", sort=True):
        per_district[district] = {
            "zone": str(district_rows["agro_ecological_zone"].iloc[0]),
            "crops": sorted(district_rows["crop"].unique().tolist()),
            "seasons": sorted(district_rows["season"].unique().tolist()),
            "classification": _classification_metrics(district_rows, decision_threshold),
            "ranking": _ranking_metrics(district_rows),
        }

    ranked["rank"] = ranked.groupby("case_id").cumcount() + 1
    drivers = ranked.apply(lambda row: agronomic_drivers(row)[0], axis=1)
    cautions = ranked.apply(lambda row: agronomic_drivers(row)[1], axis=1)
    ranked["positive_drivers"] = drivers.map(lambda items: " | ".join(items))
    ranked["cautionary_drivers"] = cautions.map(lambda items: " | ".join(items))
    ranked["explanation"] = ranked.apply(explanation_sentence, axis=1)
    columns = [
        "district",
        "agro_ecological_zone",
        "case_id",
        "season",
        "crop",
        "rank",
        "variety_id",
        "variety_name",
        "model_probability",
        "availability_penalty",
        "recommendation_score",
        "suitability_score",
        "suitability_class",
        "is_suitable",
        "available",
        "supplier",
        "availability_note",
        "data_confidence",
        "mean_rainfall_mm",
        "drought_index",
        "season_length_days",
        "soil_type",
        "soil_ph",
        "drainage",
        "elevation_m",
        "input_access",
        "production_goal",
        "resource_level",
        "market_preference",
        "positive_drivers",
        "cautionary_drivers",
        "explanation",
    ]
    recommendations = ranked.loc[ranked["rank"].le(3), columns].copy()
    metrics = {
        "method": "seen-district temporal case holdout",
        "model": model_name,
        "model_params": model_params or {},
        "decision_threshold": float(decision_threshold),
        "districts": districts,
        "test_season": test_season,
        "training_rows": int(len(train)),
        "training_districts": int(train["district"].nunique()),
        "evaluation_rows": int(len(ranked)),
        "evaluation_cases": int(ranked["case_id"].nunique()),
        "classification": _classification_metrics(ranked, decision_threshold),
        "ranking": _ranking_metrics(ranked),
        "per_district": per_district,
        "caveats": [
            f"The {test_season} cases were excluded from training, while earlier cases kept both districts represented in training.",
            "Suitability outcomes are synthetic labels derived from agronomic rules and observed yield context, not field-trial outcomes.",
            "Only one season per district is tested; Mbale's held-out season has no positive suitability labels, so district-level ROC AUC is not defined there.",
        ],
    }
    return SeenDistrictResult(metrics=metrics, recommendations=recommendations)


def _write_report(result: SeenDistrictResult) -> None:
    metrics = result.metrics
    overall = metrics["classification"]
    ranking = metrics["ranking"]
    lines = [
        "# Two Seen-District Temporal Holdout Test",
        "",
        f"**Districts tested:** {', '.join(metrics['districts'])}",
        "",
        (
            f"The {metrics['model']} model was trained on {metrics['training_rows']:,} rows while retaining earlier cases "
            f"from both districts. It was then evaluated on {metrics['evaluation_rows']:,} held-out rows "
            f"({metrics['evaluation_cases']} farmer cases) from {metrics['test_season']}."
        ),
        "",
        "## Overall results",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Accuracy | {overall['accuracy']:.3f} |",
        f"| Balanced accuracy | {overall['balanced_accuracy']:.3f} |",
        f"| Precision | {overall['precision']:.3f} |",
        f"| Recall | {overall['recall']:.3f} |",
        f"| F1 | {overall['f1']:.3f} |",
        f"| ROC AUC | {overall['roc_auc']:.3f} |",
        f"| Brier score (lower is better) | {overall['brier_score']:.4f} |",
        f"| nDCG@3 | {ranking['ndcg_at_3']:.3f} |",
        f"| Top-3 hit rate, eligible cases | {ranking['top_3_hit_rate_eligible_cases']:.3f} |",
        "",
        "## Results by district",
        "",
        "| District | Zone | Rows | Cases | Accuracy | Balanced accuracy | F1 | ROC AUC | nDCG@3 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for district in metrics["districts"]:
        district_result = metrics["per_district"][district]
        classification = district_result["classification"]
        district_ranking = district_result["ranking"]
        auc_text = f"{classification['roc_auc']:.3f}" if classification["roc_auc"] is not None else "N/A"
        lines.append(
            f"| {district} | {district_result['zone']} | {classification['rows']} | {classification['cases']} | "
            f"{classification['accuracy']:.3f} | {classification['balanced_accuracy']:.3f} | "
            f"{classification['f1']:.3f} | {auc_text} | {district_ranking['ndcg_at_3']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                f"At the frozen {metrics['decision_threshold']:.2f} threshold, the model achieves "
                f"{overall['accuracy']:.3f} accuracy, {overall['balanced_accuracy']:.3f} balanced accuracy, "
                f"and {overall['f1']:.3f} F1 on held-out cases from seen districts."
            ),
            (
                f"Only {ranking['eligible_cases']} of {metrics['evaluation_cases']} farmer cases contain a variety labelled suitable; "
                f"the top-three hit rate among those cases is {ranking['top_3_hit_rate_eligible_cases']:.3f}."
            ),
            "This is a genuine case-level test because the evaluated season was excluded from fitting, while the district itself remained known to the model.",
            "",
            "## Required caveats",
            "",
        ]
    )
    lines.extend(f"- {caveat}" for caveat in metrics["caveats"])
    lines.extend(
        [
            "",
            "Top-three recommendations and outcomes are saved in `reports/two_seen_district_recommendations.csv`.",
            "",
        ]
    )
    (REPORTS_DIR / "two_seen_district_report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_demonstrated_recommendations(result: SeenDistrictResult) -> None:
    """Write thesis-ready demonstrations matching the ranked/explained case format."""
    threshold = float(result.metrics["decision_threshold"])
    rows = result.recommendations
    lines = [
        "# Held-out Recommendation Error Cases for Two Seen Districts",
        "",
        "This section extends the Kalangala beans demonstration to Gulu and Mbale. Both are",
        "**seen-district temporal cases**: earlier cases from each district remained in training,",
        "while the displayed `2009_First` farmer cases were excluded from model fitting.",
        "",
    ]
    for index, district in enumerate(result.metrics["districts"], start=1):
        case_rows = rows[(rows["district"].eq(district)) & (rows["crop"].eq("beans"))].sort_values("rank")
        if case_rows.empty:
            continue
        context = case_rows.iloc[0]
        top = case_rows.iloc[0]
        predicted_label = "suitable" if float(top["model_probability"]) >= threshold else "not suitable"
        proxy_label = "suitable" if int(top["is_suitable"]) == 1 else "not suitable"
        lines.extend(
            [
                f"## {index}. Demonstrated Recommendation: {district} Beans Case",
                "",
                "### Farmer and agro-ecological context",
                "",
                f"- **Case ID:** `{context['case_id']}`",
                f"- **Season:** `{context['season']}`",
                f"- **Agro-ecological zone:** {context['agro_ecological_zone']}",
                f"- **Seasonal rainfall:** {float(context['mean_rainfall_mm']):,.2f} mm",
                f"- **Drought index:** {float(context['drought_index']):.3f}",
                f"- **Season length:** {int(context['season_length_days'])} days",
                f"- **Soil:** {context['soil_type']}, pH {float(context['soil_ph']):.1f}, {context['drainage']} drainage",
                f"- **Elevation:** {float(context['elevation_m']):,.0f} m",
                f"- **Farmer context:** {context['resource_level']} resources, {context['input_access']} input access, "
                f"{str(context['production_goal']).replace('_', ' ')} production goal",
                "",
                "### Ranked bean-variety recommendations",
                "",
                "| Rank | Variety | Calibrated probability | Recommendation score | Proxy outcome | Available | Data confidence |",
                "|---:|---|---:|---:|---|---|---|",
            ]
        )
        for _, row in case_rows.iterrows():
            lines.append(
                f"| {int(row['rank'])} | {row['variety_name']} | {float(row['model_probability']):.1%} | "
                f"{float(row['recommendation_score']):.3f} | {row['suitability_class']} | "
                f"{row['available']} | {row['data_confidence']} |"
            )
        lines.extend(
            [
                "",
                f"### Explanation of the leading recommendation: {top['variety_name']}",
                "",
                f"- **Positive drivers:** {top['positive_drivers'] or 'No positive agronomic driver was recorded.'}",
                f"- **Cautions:** {top['cautionary_drivers'] or 'No major caution was recorded.'}",
                f"- **Availability:** {top['availability_note']}",
                f"- **Plain-language explanation:** {top['explanation']}",
                "",
                "### Evaluation against the held-out proxy outcome",
                "",
                f"At the frozen {threshold:.2f} threshold, the leading variety is classified as **{predicted_label}**, "
                f"while its held-out synthetic proxy outcome is **{proxy_label}**.",
                "",
            ]
        )
        if predicted_label == proxy_label:
            lines.append(
                "The classification agrees with the held-out proxy label. This is a supportive demonstration, "
                "but it is not field-trial confirmation."
            )
        else:
            lines.append(
                "The classification does not agree with the held-out proxy label. This case is retained as "
                "transparent error analysis and shows why extension-officer oversight is still required."
            )
        lines.extend(["", "---", ""])

    lines.extend(
        [
            "## Comparative interpretation",
            "",
            "The Gulu case tests ranking under high drought stress and poor drainage; the Mbale case tests",
            "recommendation under much higher rainfall, moderate drainage, and a high-resource farmer context.",
            "Together, they show that the artefact produces locally differentiated ranked lists and explanations,",
            "while also exposing classification errors rather than presenting recommendations as guaranteed outcomes.",
            "",
            "> **Claim boundary:** Suitability labels are synthetic proxies. These demonstrations show the behaviour",
            "> of the decision-support prototype, not causal yield improvement or field effectiveness.",
            "",
        ]
    )
    (REPORTS_DIR / "heldout_recommendation_error_cases.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the deployed model on two seen districts.")
    parser.add_argument("districts", nargs="*", default=["Gulu", "Mbale"])
    parser.add_argument("--test-season", default="2009_First")
    args = parser.parse_args()
    if len(args.districts) != 2:
        parser.error("provide exactly two district names")

    df = pd.read_csv(DATA_PROCESSED / "modelling_dataset.csv")
    evaluation_path = REPORTS_DIR / "evaluation_metrics.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    threshold = float(evaluation.get("decision_threshold", 0.5))
    model_name = evaluation.get("selected_model", "xgboost")
    model_params = evaluation.get("xgboost_best_params", {}) if model_name == "xgboost" else {}
    result = evaluate_seen_districts(
        df,
        args.districts,
        test_season=args.test_season,
        model_name=model_name,
        model_params=model_params,
        decision_threshold=threshold,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "two_seen_district_results.json").write_text(
        json.dumps(result.metrics, indent=2),
        encoding="utf-8",
    )
    result.recommendations.to_csv(REPORTS_DIR / "two_seen_district_recommendations.csv", index=False)
    _write_report(result)
    _write_demonstrated_recommendations(result)
    print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()
