from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
GENERATED_AT = "2026-08-07T12:00:00+03:00"


def _context_rows(metrics: dict) -> list[dict]:
    model = metrics["selected_model"]
    contexts = metrics["generalization_model_comparison"][model]
    labels = {
        "case_group_cv": "Case-group CV",
        "leave_district_out": "Leave-district-out",
        "leave_zone_out": "Leave-zone-out",
        "hold_out_season": "Hold-out-season",
    }
    rows = []
    for key, label in labels.items():
        values = contexts[key]
        tuned = values["threshold_tuned_metrics"]
        rows.append(
            {
                "validation": label,
                "accuracy": tuned["accuracy"],
                "balanced_accuracy": tuned["balanced_accuracy"],
                "f1": tuned["f1"],
                "roc_auc": values["roc_auc"],
                "brier_score": values["brier_score"],
            }
        )
    return rows


def _source(source_id: str, label: str, path: str, description: str) -> dict:
    reader = "read_json_auto" if path.endswith(".json") else "read_csv_auto"
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": f"SELECT * FROM {reader}('{path}')",
            "description": description,
            "executed_at": GENERATED_AT,
            "tables_used": [path],
        },
    }


def main() -> None:
    artifact_path = REPORTS / "technical_feedback_artifact.json"
    baseline_path = REPORTS / "baseline_evaluation_metrics_pre_chirps.json"
    current_path = REPORTS / "evaluation_metrics.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    current = json.loads(current_path.read_text(encoding="utf-8"))

    before = _context_rows(baseline)
    after = _context_rows(current)
    comparison = []
    for old, new in zip(before, after):
        row = {"validation": new["validation"]}
        for metric in ("accuracy", "balanced_accuracy", "f1", "roc_auc", "brier_score"):
            row[f"baseline_{metric}"] = old[metric]
            row[f"new_{metric}"] = new[metric]
            row[f"delta_{metric}"] = new[metric] - old[metric]
        comparison.append(row)
    pd.DataFrame(comparison).to_csv(REPORTS / "accuracy_improvement_comparison.csv", index=False)

    manifest = artifact["manifest"]
    snapshot = artifact["snapshot"]
    manifest["title"] = "Technical Response to Panel Feedback: Accuracy Improvement Update"
    manifest["description"] = (
        "Leakage-safe CHIRPS enrichment, grouped Random Forest retraining, before/after accuracy evidence, "
        "and the remaining generalization limits of the Uganda seed-variety recommendation prototype."
    )
    manifest["generatedAt"] = GENERATED_AT
    snapshot["generatedAt"] = GENERATED_AT

    summary = snapshot["datasets"]["summary"][0]
    case = after[0]
    district = after[1]
    zone = after[2]
    season = after[3]
    row_split = current["validation_row_split_optimistic"]
    summary.update(
        {
            "row_split_bacc": row_split["balanced_accuracy"],
            "row_split_overlap": row_split["mean_case_overlap"],
            "case_group_bacc": case["balanced_accuracy"],
            "district_bacc": district["balanced_accuracy"],
            "zone_bacc": zone["balanced_accuracy"],
            "season_bacc": season["balanced_accuracy"],
            "grouped_overlap": 0.0,
            "selected_model": "Random Forest",
            "threshold": current["decision_threshold"],
            "selection_score": current["selection_score"],
            "baseline_selection_score": baseline["selection_score"],
            "case_accuracy": case["accuracy"],
            "baseline_case_accuracy": before[0]["accuracy"],
            "calibrated_brier": current["calibration"]["brier_sigmoid"],
            "baseline_calibrated_brier": baseline["calibration"]["brier_sigmoid"],
        }
    )

    validation_rows = pd.read_csv(REPORTS / "generalization_summary.csv").to_dict("records")
    snapshot["datasets"]["validation_detail"] = validation_rows
    validation_long = []
    for row in validation_rows:
        for metric, label in (("balanced_accuracy", "Balanced accuracy"), ("roc_auc", "ROC-AUC")):
            validation_long.append(
                {
                    "validation": row["validation"],
                    "metric": label,
                    "value": row[metric],
                    "accuracy": row["accuracy"],
                    "f1": row["f1"],
                    "brier_score": row["brier_score"],
                    "group_overlap": row["group_overlap"],
                }
            )
    snapshot["datasets"]["validation_long"] = validation_long

    model_labels = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "extra_trees": "Extra Trees",
        "hist_gradient_boosting": "Hist. Gradient Boosting",
        "xgboost": "XGBoost",
    }
    complexities = {
        "logistic_regression": "linear baseline",
        "random_forest": "regularized bagging",
        "extra_trees": "randomized bagging",
        "hist_gradient_boosting": "regularized boosting",
        "xgboost": "regularized boosting",
    }
    model_rows = []
    for name, contexts in current["generalization_model_comparison"].items():
        model_rows.append(
            {
                "model_label": model_labels[name],
                "selection_score": current["generalization_selection_scores"][name],
                "case_bacc": contexts["case_group_cv"]["balanced_accuracy"],
                "district_bacc": contexts["leave_district_out"]["balanced_accuracy"],
                "zone_bacc": contexts["leave_zone_out"]["balanced_accuracy"],
                "season_bacc": contexts["hold_out_season"]["balanced_accuracy"],
                "complexity": complexities[name],
            }
        )
    snapshot["datasets"]["model_selection"] = model_rows

    snapshot["datasets"]["accuracy_comparison"] = comparison
    comparison_long = []
    for row in comparison:
        for run, field in (("Before CHIRPS", "baseline_balanced_accuracy"), ("After CHIRPS", "new_balanced_accuracy")):
            comparison_long.append(
                {
                    "validation": row["validation"],
                    "run": run,
                    "value": row[field],
                    "accuracy": row["baseline_accuracy"] if run.startswith("Before") else row["new_accuracy"],
                    "f1": row["baseline_f1"] if run.startswith("Before") else row["new_f1"],
                    "roc_auc": row["baseline_roc_auc"] if run.startswith("Before") else row["new_roc_auc"],
                }
            )
    snapshot["datasets"]["accuracy_comparison_long"] = comparison_long

    audit = snapshot["datasets"]["audit_checks"]
    for row in audit:
        if row["check"] == "Sparse predictors excluded":
            dropped = len(current["feature_policy"]["dropped_sparse_features"])
            total = current["feature_policy"]["candidate_features"]
            row["result"] = f"{dropped} of {total} candidate features"
    audit.insert(
        4,
        {
            "order": 5,
            "check": "Historical rainfall coverage",
            "result": "77 of 80 districts; 154 of 160 district-season profiles",
            "implication": "Pre-2008 CHIRPS normals add broad climate context without future-weather leakage.",
        },
    )

    comparison_source = _source(
        "accuracy_comparison",
        "Before-and-after grouped validation",
        "reports/accuracy_improvement_comparison.csv",
        "Baseline versus CHIRPS-enriched Random Forest results under identical grouped validation definitions.",
    )
    chirps_source = _source(
        "chirps_panel",
        "Uganda admin-2 CHIRPS monthly rainfall panel",
        "datasets/uganda_admin2_chirps_monthly_panel_1981_2026.csv",
        "District-month rainfall panel; only 1981–2007 records are used for model features.",
    )
    sources = [source for source in manifest["sources"] if source["id"] not in {"accuracy_comparison", "chirps_panel"}]
    for source in sources:
        if "query" in source:
            source["query"]["executed_at"] = GENERATED_AT
    sources.extend([comparison_source, chirps_source])
    manifest["sources"] = sources
    artifact["sources"] = sources

    cards = {card["id"]: card for card in manifest["cards"]}
    cards["row_split_card"]["description"] = "Optimistic row-level diagnostic; case overlap remains 100%."
    cards["case_group_card"]["description"] = "Primary seen-district-and-season estimate with each farmer case confined to one fold."
    cards["district_card"]["description"] = "Spatial transfer remains weak and did not materially improve."
    cards["zone_card"]["description"] = "Hardest spatial test remains near chance."

    for chart in manifest["charts"]:
        if chart["id"] == "validation_chart":
            chart["subtitle"] = "Grouped designs have zero overlap; the row split is retained only as an optimistic diagnostic."
        if chart["id"] == "model_selection_chart":
            chart["subtitle"] = "Random Forest leads Extra Trees by 0.52 percentage points on the grouped composite."
    comparison_chart = {
        "id": "accuracy_comparison_chart",
        "title": "Balanced accuracy before and after CHIRPS enrichment",
        "subtitle": "Case and season evidence improved; zone-level transfer remains near chance.",
        "headerMarkdown": "Both runs use the same case-, district-, zone-, and season-group definitions. Higher is better.",
        "intent": "comparison",
        "question": "Did leakage-safe historical rainfall features improve grouped balanced accuracy?",
        "rationale": "Grouped horizontal bars compare the same metric and validation contexts before and after enrichment.",
        "type": "horizontalBar",
        "dataset": "accuracy_comparison_long",
        "sourceId": "accuracy_comparison",
        "valueFormat": "percent",
        "encodings": {
            "x": {"field": "validation", "type": "nominal", "label": "Validation design"},
            "y": {"field": "value", "type": "quantitative", "label": "Balanced accuracy", "format": "percent"},
            "color": {"field": "run", "type": "nominal", "label": "Model run"},
            "tooltip": [
                {"field": "accuracy", "type": "quantitative", "label": "Accuracy", "format": "percent"},
                {"field": "f1", "type": "quantitative", "label": "F1", "format": "percent"},
                {"field": "roc_auc", "type": "quantitative", "label": "ROC-AUC", "format": "percent"},
            ],
        },
        "referenceLines": [{"axis": "y", "value": 0.5, "label": "Chance reference", "lineStyle": "dashed", "color": "neutral"}],
        "layout": "full",
    }
    manifest["charts"] = [chart for chart in manifest["charts"] if chart["id"] != comparison_chart["id"]]
    manifest["charts"].append(comparison_chart)

    comparison_table = {
        "id": "accuracy_comparison_table",
        "title": "Grouped validation deltas",
        "subtitle": "Exact before-and-after differences; positive deltas indicate improvement except for Brier score.",
        "dataset": "accuracy_comparison",
        "sourceId": "accuracy_comparison",
        "defaultSort": {"field": "validation", "direction": "asc"},
        "density": "dense",
        "columns": [
            {"field": "validation", "label": "Validation design", "type": "text"},
            {"field": "baseline_accuracy", "label": "Prior accuracy", "format": "percent"},
            {"field": "new_accuracy", "label": "New accuracy", "format": "percent"},
            {"field": "delta_accuracy", "label": "Accuracy delta", "format": "percent", "movement": True},
            {"field": "baseline_balanced_accuracy", "label": "Prior BAcc", "format": "percent"},
            {"field": "new_balanced_accuracy", "label": "New BAcc", "format": "percent"},
            {"field": "delta_balanced_accuracy", "label": "BAcc delta", "format": "percent", "movement": True},
        ],
        "layout": "full",
    }
    manifest["tables"] = [table for table in manifest["tables"] if table["id"] != comparison_table["id"]]
    manifest["tables"].append(comparison_table)
    for table in manifest["tables"]:
        if table["id"] == "validation_table":
            table["subtitle"] = "Current pipeline metrics; grouped overlaps are zero and the case threshold is 0.40."
        if table["id"] == "model_table":
            table["subtitle"] = "Random Forest has the highest four-context selection score after retraining."

    blocks = {block["id"]: block for block in manifest["blocks"]}
    blocks["title"]["body"] = "# Technical Response to Panel Feedback: Accuracy Improvement Update"
    blocks["technical_summary"]["body"] = (
        "## Technical Summary\n\nA compatible public rainfall source was integrated and the model was retrained without relaxing the overfitting controls. "
        "Five CHIRPS normals derived only from 1981–2007 cover 77 of 80 districts. Random Forest remains selected, with a larger minimum leaf size of ten. "
        "The grouped selection score increased from **0.5650 to 0.5762**; primary seen-case accuracy increased from **62.2% to 64.5%**, balanced accuracy from **62.9% to 66.1%**, and ROC-AUC from **67.5% to 71.9%**. "
        "The improvement is real but bounded: leave-zone-out performance remains near chance, and the labels remain synthetic proxies."
    )
    blocks["validation_interpretation"]["body"] = (
        "### Interpretation\n\nThe current case-group estimate is **64.5% accuracy**, **66.1% balanced accuracy**, and **71.9% ROC-AUC**. "
        "Leave-district-out balanced accuracy is **55.8%**, while leave-zone-out balanced accuracy is **50.4%**. "
        "The result supports improved within-distribution discrimination, not reliable national spatial transfer."
    )
    blocks["model_interpretation"]["body"] = (
        "### Interpretation\n\nRandom Forest now scores **0.5762** on the four-context composite, compared with **0.5710** for Extra Trees. "
        "The selected forest uses depth eight, 300 trees, and at least ten samples per leaf. Sigmoid calibration reduced grouped Brier error from **0.2112 to 0.2083**."
    )
    blocks["scope_metrics"]["body"] = (
        "## The Rainfall Dataset Improved Seen-Case Evidence\n\nThe integrated CHIRPS panel contributes annual mean, annual variability, coefficient of variation, March–June mean, and August–November mean rainfall. "
        "All features stop at 2007, before the 2008–2009 outcome rows. The district-wide iSDA proxy was also tested but rejected because it reduced the four-context score and weakened held-out-district performance."
    )
    blocks["methodology"]["body"] = (
        "## Model and Validation Specification\n\nThe training table contains 8,256 case–variety rows from 563 farmer cases, 80 districts, four crops, and 57 varieties. "
        "Exact district and season identifiers remain excluded. Model selection averages a composite of balanced accuracy, F1, and ROC-AUC across case, district, zone, and season groups. "
        "The decision threshold is tuned only from case-group out-of-fold scores, and calibration is fitted from grouped out-of-fold predictions."
    )
    blocks["limitations"]["body"] = (
        "## The Improvement Does Not Resolve Spatial Generalization\n\nCase-group accuracy improved by **2.3 percentage points** and balanced accuracy by **3.3 points**. "
        "Hold-out-season accuracy improved by **5.9 points** under its own tuned threshold. Conversely, leave-district-out balanced accuracy was effectively flat and leave-zone-out balanced accuracy declined by **1.7 points**. "
        "The target is still a synthetic proxy—65% within-crop yield percentile plus 35% agronomic compatibility—not an observed variety × district × season field outcome."
    )
    blocks["seen_stress"]["body"] = (
        "## Gulu and Mbale Remain a Negative Temporal Stress Test\n\nWith 2009_First withheld but earlier Gulu and Mbale cases retained, the model predicts every evaluated candidate as positive at the frozen 0.40 threshold. "
        "Across 114 rows, accuracy is **13.2%**, balanced accuracy **50.0%**, F1 **23.3%**, and ROC-AUC **22.2%**. Only one of eight cases contains a positive candidate. "
        "This narrow, imbalanced test is not the primary accuracy estimate, but it shows that prior district exposure does not guarantee robust future-season classification."
    )
    blocks["recommendations"]["body"] = (
        "## Recommended Next Steps\n\n1. Keep the CHIRPS-enriched Random Forest as the current prototype because it improves the predeclared grouped composite.\n2. Do not add the tested district-wide soil proxy to this model; its spatial validation effect was negative.\n3. Obtain independent NARO/ZARDI variety-trial outcomes before claiming field validity or deployment readiness.\n4. Add at least three more seasons and preregister the final threshold before prospective evaluation.\n5. Report the 64.5% seen-case accuracy together with balanced accuracy, ROC-AUC, and the weak zone result."
    )
    blocks["further_questions"]["body"] = (
        "## Further Questions\n\n- Can NARO or ZARDI provide named-variety trial outcomes with location and season identifiers?\n- What minimum recall and false-recommendation rate are acceptable to Ugandan agronomists?\n- Should deployment claims be limited to validated districts until zone-level evidence improves?"
    )

    comparison_blocks = [
        {"id": "accuracy_gain", "type": "markdown", "body": "## Accuracy Increased, but Not in Every Generalization Setting"},
        {"id": "accuracy_comparison_chart_block", "type": "chart", "chartId": "accuracy_comparison_chart", "layout": "full"},
        {
            "id": "accuracy_comparison_interpretation",
            "type": "markdown",
            "sourceId": "accuracy_comparison",
            "body": "### What changed\n\nThe largest defensible gain is in case-group discrimination, where balanced accuracy rose from **62.9% to 66.1%**. "
            "Season discrimination also improved in ROC-AUC, while district performance remained broadly unchanged. The zone decline prevents a claim of uniformly stronger geographic generalization.",
        },
        {"id": "accuracy_comparison_table_block", "type": "table", "tableId": "accuracy_comparison_table", "layout": "full"},
    ]
    ordered = []
    for block in manifest["blocks"]:
        if block["id"] in {item["id"] for item in comparison_blocks}:
            continue
        ordered.append(blocks.get(block["id"], block))
        if block["id"] == "validation_table_block":
            ordered.extend(comparison_blocks)
    manifest["blocks"] = ordered

    artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
