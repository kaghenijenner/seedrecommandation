# Panel Technical Correction Matrix

| Required correction | Action completed | Verification artifact | Status |
| --- | --- | --- | --- |
| Mitigate overfitting | Case-grouped tuning; grouped model selection; regularized candidates; sparse-feature pruning; identifier removal. | `src/seedrec/model.py`, `reports/evaluation_metrics.json` | Completed for prototype |
| Justify model choices | Added dataset-specific role and empirical selection evidence for LR, RF, Extra Trees, HGB, and XGBoost. | `docs/METHODOLOGY.md`, `reports/generalization_model_comparison.csv` | Completed |
| Strengthen generalization evidence | Added zero-overlap case, district, zone, and season validation with classification, calibration, and ranking metrics. | `reports/generalization_summary.csv`, `reports/generalization_validation.png` | Completed with limitations |
| Align methodology and objective | Connected integration, recommendation, explainability, resource constraints, and generalization to explicit methods and outputs. | `docs/METHODOLOGY.md`, technical report | Completed |
| Document limitations | Added synthetic-label, sparse-data, eligibility, temporal, and spatial-transfer boundaries. | `docs/TECHNICAL_CORRECTIONS.md`, `reports/data_quality_audit.json` | Completed |

## Clearance Note

“Completed” means the software and thesis evidence now address the methodological criticism. It
does not mean field validity has been established. Variety-level field trials and prospective
deployment data remain external research requirements.
