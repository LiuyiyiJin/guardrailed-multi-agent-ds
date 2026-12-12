---
name: ds-feature-engineering
description: Build leakage-safe tabular features using sklearn Pipelines so learned preprocessing is fit only inside training folds.
---

# Feature Engineering

Separate numeric and categorical columns with a `ColumnTransformer`. Put imputation, encoding, scaling, and learned feature construction inside the pipeline. Never fit a transformer or selector on the full dataset before splitting.
