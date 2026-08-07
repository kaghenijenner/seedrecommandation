# Technical Corrections Following the Research Panel

## Technical Summary

The panel's concerns about overfitting and insufficient generalization were valid. The former
row-level split placed rows from every farmer case in both training and test folds, producing an
optimistic evaluation. The corrected pipeline groups by farmer case, district, agro-ecological
zone, and season; removes non-portable identifiers and highly sparse features; applies stronger
regularization; and selects the model using grouped evidence rather than a preferred algorithm.

The corrected selection chose Random Forest. After adding leakage-safe 1981–2007 CHIRPS rainfall
normals, its case-group balanced accuracy is 0.661 and its leave-district-out balanced accuracy
is 0.558. These are materially below the 0.881 optimistic
row-split result, but they are more defensible estimates of performance.

## Corrections Implemented

| Panel issue | Technical correction | Evidence |
| --- | --- | --- |
| Overfitting | Replaced row-level selection with case-grouped tuning and four-context model comparison. | `reports/evaluation_metrics.json` |
| Potential memorization | Removed exact district and season codes from predictors. | `src/seedrec/data.py` |
| Sparse location fingerprints | Dropped predictors with more than 80% missingness. | `feature_policy` in evaluation metrics |
| Weak regularization | Constrained tree depth/leaf size, strengthened L1/L2 penalties, added subsampling and early stopping. | `src/seedrec/model.py` |
| Weak model justification | Assigned each model a dataset-specific hypothesis and selected using the same grouped evidence. | `docs/METHODOLOGY.md` and `reports/generalization_model_comparison.csv` |
| Insufficient generalization | Added case-, district-, zone-, and season-grouped comparisons plus out-of-fold ranking metrics. | `validation_grouped` in evaluation metrics |
| Ranking leakage | Removed ground-truth suitability from recommendation tie-breaking. | `src/seedrec/recommend.py` |
| Misleading top-k reporting | Added eligible-case counts and conditional hit rates. | `src/seedrec/evaluate.py` |
| Calibration leakage | Cross-fitted calibration from case-group out-of-fold probabilities. | `calibration` in evaluation metrics |
| Unclear data limitations | Added automated grain, missingness, overlap, label, and coverage audit. | `reports/data_quality_audit.json` |
| Sparse portable climate context | Added five pre-outcome CHIRPS rainfall-normal features covering 77 of 80 model districts. | `data/raw/location_profiles.csv` |

## Corrected Performance Evidence

| Validation design | Accuracy | Balanced accuracy | F1 | ROC-AUC | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| Row split | 0.859 | 0.881 | 0.845 | 0.976 | Optimistic diagnostic; mean case overlap is 100%. |
| Case-group CV | 0.645 | 0.661 | 0.620 | 0.719 | Primary within-distribution estimate; zero case overlap. |
| Leave-district-out | 0.525 | 0.558 | 0.540 | 0.560 | Modest transfer to held-out districts. |
| Leave-zone-out | 0.474 | 0.504 | 0.492 | 0.509 | Near-chance transfer to a completely held-out zone. |
| Hold-out-season | 0.617 | 0.637 | 0.600 | 0.707 | Moderate temporal discrimination across only two season-years. |

The corrected evidence mitigates methodological overfitting and makes the remaining
generalization limitation visible. It does not claim that overfitting is fully solved.

## Why the Models Were Retained

- **Logistic Regression** establishes an interpretable linear baseline and tests whether complex
  interaction learners add value.
- **Random Forest** handles nonlinear agronomic interactions while bagging, depth limits, and
  a minimum of ten samples per leaf control variance. It achieved the best
  generalization-aware selection score (0.5762).
- **Extra Trees** tests whether stronger feature/split randomization improves transfer. Its score
  (0.5710) was lower than Random Forest under the predeclared selection rule.
- **Histogram Gradient Boosting** provides an efficient regularized boosting comparison with
  early stopping.
- **XGBoost** tests regularized boosted trees and supports SHAP, but its grouped selection score
  (0.5422) did not justify deployment over Random Forest.

## Remaining Limitations

1. Suitability is a synthetic proxy rather than an independent field-trial outcome.
2. Only two season-years are available, limiting temporal inference.
3. Eleven districts contain a single target class, complicating district-specific metrics.
4. Only 224 of 563 farmer cases contain at least one variety labelled suitable.
5. Leave-zone-out ROC-AUC is 0.509, so national deployment is not supported by current evidence.

## Negative Seen-District Robustness Check

A separate temporal holdout retained earlier Gulu and Mbale cases in training but withheld their
`2009_First` cases. This is a **seen-district** test, not an unseen-district test. Across 114
candidate rows and eight farmer cases, balanced accuracy was 0.500, F1 was 0.233, and ROC-AUC
was 0.222. Only one of the eight cases had any positive candidate, while Mbale had no positives,
so the result is an intentionally difficult and unstable stress test rather than an overall
performance estimate. It nevertheless demonstrates that prior district exposure does not ensure
temporal robustness and that prospective multi-season validation remains necessary. Full results
are in `reports/two_seen_district_report.md`.

## Thesis Claim That the Evidence Supports

The study demonstrates a reproducible, explainable prototype for integrating heterogeneous
Ugandan agricultural data and ranking seed varieties. Grouped validation shows useful but
limited within-distribution and temporal discrimination, with weak spatial transfer. The model
should therefore be presented as a research and decision-support prototype requiring
independent field outcomes and prospective geographic validation before deployment.
