# Titanic Multi-Agent Data Science Report

Validator verdict: **go**

## Protocol
The dataset was split with stratification before fitting. Model selection used 5-fold stratified CV on the training partition only. Preprocessing is inside the sklearn Pipeline. The hold-out was evaluated after selection and was not used to tune the model.

## Hold-out metrics

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy baseline | 0.615 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.832 | 0.815 | 0.810 | 0.739 | 0.773 | 0.868 |

## Artifacts
- `metrics.json` — CV and hold-out metrics
- `run_metadata.json` — contract and environment
- `agent_log.json` — role actions and evidence
- `confusion_matrix.png` — final hold-out diagnostic

## Limitations
This is a small teaching dataset and not evidence of deployment performance. Results depend on the public dataset version and a single fixed split.