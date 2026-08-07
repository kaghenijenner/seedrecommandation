# Technical feedback report chart map

| Figure | Dataset | Encodings | Intended takeaway |
| --- | --- | --- | --- |
| Performance by validation design | `validation_long` | validation design on x, score on y, metric as colour | The row split is optimistic; grouped spatial transfer is materially weaker. |
| Generalization-aware model selection | `model_selection` | model on x, composite selection score on y | Random Forest wins narrowly over Extra Trees; XGBoost is not privileged. |

The charts use native report rendering, percent scales for bounded scores, a 50% chance
reference where relevant, direct technical subtitles, and accessible categorical colours.
The separate `generalization_validation.png` is retained as the thesis-ready static figure.
