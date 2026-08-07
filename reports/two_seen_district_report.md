# Two Seen-District Temporal Holdout Test

**Districts tested:** Gulu, Mbale

The random_forest model was trained on 8,142 rows while retaining earlier cases from both districts. It was then evaluated on 114 held-out rows (8 farmer cases) from 2009_First.

## Overall results

| Metric | Result |
|---|---:|
| Accuracy | 0.132 |
| Balanced accuracy | 0.500 |
| Precision | 0.132 |
| Recall | 1.000 |
| F1 | 0.233 |
| ROC AUC | 0.222 |
| Brier score (lower is better) | 0.3280 |
| nDCG@3 | 0.250 |
| Top-3 hit rate, eligible cases | 1.000 |

## Results by district

| District | Zone | Rows | Cases | Accuracy | Balanced accuracy | F1 | ROC AUC | nDCG@3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gulu | Northern Uganda farming systems | 57 | 4 | 0.263 | 0.500 | 0.417 | 0.524 | 0.250 |
| Mbale | Eastern and Mt Elgon farming systems | 57 | 4 | 0.000 | 0.000 | 0.000 | N/A | 0.250 |

## Interpretation

At the frozen 0.40 threshold, the model achieves 0.132 accuracy, 0.500 balanced accuracy, and 0.233 F1 on held-out cases from seen districts.
Only 1 of 8 farmer cases contain a variety labelled suitable; the top-three hit rate among those cases is 1.000.
This is a genuine case-level test because the evaluated season was excluded from fitting, while the district itself remained known to the model.

## Required caveats

- The 2009_First cases were excluded from training, while earlier cases kept both districts represented in training.
- Suitability outcomes are synthetic labels derived from agronomic rules and observed yield context, not field-trial outcomes.
- Only one season per district is tested; Mbale's held-out season has no positive suitability labels, so district-level ROC AUC is not defined there.

Top-three recommendations and outcomes are saved in `reports/two_seen_district_recommendations.csv`.
