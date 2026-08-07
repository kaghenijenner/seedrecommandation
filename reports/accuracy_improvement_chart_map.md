# Accuracy Improvement Report Chart Map

| Report section | Analytical question | Family / type | Fields | Supported claim | Palette policy | Delivery |
| --- | --- | --- | --- | --- | --- | --- |
| Accuracy increased, but not everywhere | Did pre-2008 CHIRPS enrichment improve balanced accuracy under the same grouped designs? | Comparison / grouped horizontal bar | validation, run, balanced accuracy; accuracy, F1, ROC-AUC in tooltips | Case and season evidence improved; zone transfer did not. | Hard two-root cap plus neutral 0.50 reference | `reports/technical_feedback_report.html` |
| Corrected validation evidence | How does performance vary by validation design? | Comparison / grouped horizontal bar | validation, metric, value | Row-split results remain optimistic relative to grouped estimates. | Hard two-root cap plus neutral 0.50 reference | `reports/technical_feedback_report.html` |
| Model selection | Which candidate best balances four grouped contexts? | Comparison / horizontal bar | model, selection score | Random Forest remains the strongest grouped candidate. | Single-root preferred | `reports/technical_feedback_report.html` |

All charts use reviewed pipeline outputs at the case–variety grain. The comparison chart has eight rows (four validation categories × two model runs), uses identical metric definitions in both runs, and is rendered full-width in the portable report.
