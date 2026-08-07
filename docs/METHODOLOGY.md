# Methodology Implementation Notes

## Design Science Artefact

The implemented artefact has two parts:

1. A reproducible data and modelling pipeline.
2. A small Streamlit decision-support prototype.

The artefact is designed to be evaluated by predictive performance, ranking quality, explanation plausibility, and stakeholder usefulness.

## Data Integration

The pipeline integrates four CSV inputs:

- `seed_varieties.csv`
- `location_profiles.csv`
- `farmer_context.csv`
- `seed_availability.csv`

The integration workflow standardizes text fields, joins farmer cases to location profiles, expands each case across candidate seed varieties, joins local seed availability, and creates a modelling-ready dataset.

### Variety catalogue

The variety catalogue is the union of (a) NARO compendium varieties with measured agronomic
traits and (b) the full NARO licensed seed catalogue for the modelled crops (maize, beans,
groundnuts, rice). Varieties without a measured trait record receive crop-level proxy traits
and are flagged with `trait_source = "imputed"`; this is surfaced as lower `data_confidence`
(proposal sec. 2.4.5, 3.4.1). Two real per-variety signals — `release_year` (parsed from the
NVIN) and `licensed_company_count` — keep imputed varieties distinguishable. This raises the
candidate pool from 2 to roughly 11–20 varieties per case so the ranking task is meaningful.

## Model Development

The system compares five classifiers chosen to test increasing levels of non-linearity while
remaining suitable for mixed tabular agricultural data:

| Model | Dataset-specific role |
| --- | --- |
| Logistic Regression | Transparent linear baseline; tests whether added non-linearity is justified. |
| Random Forest | Regularized bagged-tree model for non-linear climate, soil, farmer-resource, and variety-trait interactions; robust to scaling and moderate noise. |
| Extra Trees | Higher-randomness tree ensemble used to test whether additional variance reduction improves spatial/temporal transfer. |
| Histogram Gradient Boosting | Efficient boosted-tree comparison with early stopping and explicit L2 regularization. |
| XGBoost | Regularized boosted-tree candidate for complex interactions and SHAP compatibility; it is not privileged during final selection. |

All hyperparameter search and candidate-model comparison keep every `case_id` in exactly one
fold. Selection uses the mean of a composite (ROC-AUC, balanced accuracy, and F1) across four
contexts: case-group CV, leave-district-out, leave-zone-out, and hold-out-season validation.
When scores are within 0.005, the simpler candidate is preferred. This evidence-based rule
selected the regularized Random Forest rather than the originally proposed XGBoost.

Probability calibration is assessed from case-group out-of-fold scores. Isotonic and sigmoid
maps are cross-fitted by case; calibration is applied only when the Brier score improves by more
than 0.0001. The final run applied sigmoid calibration.

### Overfitting controls

- Exact `district` and year-season identifiers are retained for filtering and grouped validation
  but excluded from predictors; portable agro-climatic variables represent location instead.
- Features with more than 80% missing values are excluded from fitting. This removes fully absent
  farm-size data and mostly absent NDVI, detailed climate, and iSDA layers that could otherwise
  act as location-specific missingness fingerprints.
- Five CHIRPS rainfall-normal features are computed from 1981–2007 only, before the 2008–2009
  outcome rows. They cover 77 of 80 model districts and therefore add portable climate context
  without using future weather or the target yield.
- Random Forest, Extra Trees, Histogram Gradient Boosting, and XGBoost use constrained depth or
  leaf size, stronger regularization, subsampling, and/or early stopping.
- The recommendation rank is resolved only from model probability, availability penalty, and a
  stable variety-name tie-break. Ground-truth suitability is never used to sort predictions.
- Threshold selection prioritizes balanced accuracy and F1 over raw accuracy.

The target is `is_suitable`, derived from the synthetic suitability score. In the final research
dataset, replace this with observed suitability, yield-performance class, or expert-labelled
suitability.

## Recommendation Output

The system generates a ranked list with:

- Variety name.
- Suitability and recommendation scores.
- Rank.
- Positive drivers.
- Cautionary drivers.
- Seed availability note.
- Data confidence level.

## Explainability

Explanations are layered (proposal sec. 2.6.3):

1. **Plain-language (farmer):** a friendly sentence per recommendation. An optional Gemini LLM
   phrasing is available behind `SEEDREC_USE_GEMINI=1`; the default is a deterministic, offline
   agronomic sentence.
2. **Agronomic (extension officer):** rule-based positive drivers and cautions.
3. **Technical (researcher):** global SHAP importance (`feature_importance.csv` +
   `shap_global_summary.png`), per-recommendation local SHAP contributions, and LIME local
   explanations. SHAP/feature-importance fall back gracefully if a model is unsupported, and the
   SHAP helpers unwrap a calibrated classifier to the underlying tree when needed.

## Validation

The unit of resampling is matched to the generalization claim:

- **Row-split CV** is retained only as an explicitly labelled optimistic diagnostic. All five
  row folds contain farmer cases that also occur in their training fold, so it is not used for
  model selection or thesis claims.
- **Case-group CV** keeps all candidate varieties for one farmer case together and is the primary
  within-distribution estimate.
- **Leave-district-out CV** tests transfer to districts excluded from each training fold.
- **Leave-zone-out CV** tests the harder transfer to an entire agro-ecological zone.
- **Hold-out-season CV** tests temporal transfer between the two available season-years.

Every grouped output records `group_overlap = 0`. The selected model is evaluated at a threshold
fixed from case-group out-of-fold predictions, and probability-independent ROC-AUC plus Brier
calibration error are reported alongside threshold-dependent metrics.

The final selected Random Forest produced the following corrected results:

| Validation design | Balanced accuracy | F1 | ROC-AUC |
| --- | ---: | ---: | ---: |
| Row split (optimistic diagnostic) | 0.881 | 0.845 | 0.976 |
| Case-group CV | 0.661 | 0.620 | 0.719 |
| Leave-district-out | 0.558 | 0.540 | 0.560 |
| Leave-zone-out | 0.504 | 0.492 | 0.509 |
| Hold-out-season | 0.637 | 0.600 | 0.707 |

The large gap between the row split and grouped designs is reported as evidence of the original
overfitting problem, not hidden. Compared with the previous grouped model, the CHIRPS-enriched
run raised case-group accuracy from 0.622 to 0.645 and balanced accuracy from 0.629 to 0.661.
Spatial generalization remains modest, so the current artefact supports prototype feasibility
rather than deployment-readiness.

Other outputs: classification metrics, ranking metrics (top-k, precision@k, recall@k, nDCG@k, MRR
at k=3 and 5), calibration (Brier), agro-ecological/resource summary, and fairness-style ranking
splits by resource level and zone (`fairness_*.csv`, proposal sec. 3.8.3).

Ranking reports distinguish all cases from **eligible cases** containing at least one variety
labelled suitable. Only 224 of 563 cases (39.8%) are eligible, so an eligible-case hit rate must
never be presented without that denominator.

### Objective-to-evidence alignment

| Research objective component | Implemented method | Result or evidence |
| --- | --- | --- |
| Integrate heterogeneous Uganda agricultural data | Audited joins across farmer, location, variety, and availability tables at the case-variety grain | 8,256 rows, 563 cases, 80 districts, and no duplicate case-variety keys |
| Recommend seed varieties | Probability-based ranking with availability penalties and no target-derived tie-break | Out-of-fold case-level ranking metrics and recommendation files |
| Provide explainability | Global SHAP/importance plus local SHAP, LIME, agronomic reasons, and cautions | `reports/feature_importance.csv`, SHAP figure, and explanation report |
| Address resource constraints | Resource-level features, availability adjustment, and stratified summaries | `reports/fairness_resource_level.csv` and recommendation availability notes |
| Establish generalization | Case-, district-, zone-, season-grouped validation plus a seen-district temporal stress test | Corrected metrics in `reports/generalization_summary.csv` and `reports/two_seen_district_results.json` |

The implementation therefore addresses every part of the objective, while the evidence limits
the generalization claim to prototype feasibility. The low seen-district temporal stress-test
result further rules out a deployment-readiness interpretation.

## Claim Boundary

The outcome remains a synthetic proxy: 65% observed within-crop yield percentile and 35%
agronomic compatibility. No model result establishes field effectiveness, causal yield benefit,
or readiness for national deployment. Stronger evidence requires independent variety-level
field trials, additional seasons, and prospective evaluation in districts not used for model
development.
