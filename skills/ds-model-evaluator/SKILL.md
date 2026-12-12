---
name: ds-model-evaluator
description: Evaluate baselines and candidate classifiers with training-only validation, multiple metrics, and an untouched hold-out.
---

# Model Evaluator

Fit a `DummyClassifier` baseline and at least one candidate. Use stratified cross-validation only on the training partition. Report accuracy, balanced accuracy, precision, recall, F1, and ROC AUC. Evaluate the selected pipeline once on the untouched hold-out and do not tune from that result.
