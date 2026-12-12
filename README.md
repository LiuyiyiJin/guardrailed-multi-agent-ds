# Guardrailed Multi-Agent Data Science

An end-to-end, reproducible multi-agent data-science system for Titanic survival prediction. The project is designed to make reward hacking and data leakage difficult to hide.

## Included

- Six reusable `SKILL.md` files under `skills/`.
- A role-based multi-agent runner in `src/run_experiment.py`.
- Leakage and contract tests in `tests/test_contracts.py`.
- Generated metrics, plots, logs, and report in `artifacts/` after running.
- A video capture plan in `VIDEO_SCRIPT.md` (video itself is intentionally not included).

## Run

```bash
python -m pip install -r requirements.txt
python -m src.run_experiment
pytest -q
```

The script downloads the public Titanic table through seaborn on first run. No raw dataset is committed.

## Anti-leakage contract

1. The final hold-out test set is split before any model fitting and is not used for model choice.
2. The split is stratified on the target.
3. All learned preprocessing is inside an sklearn `Pipeline`/`ColumnTransformer`.
4. A `DummyClassifier` baseline is evaluated with the same hold-out and metric set.
5. Model selection uses cross-validation on the training partition only.
6. The hold-out is evaluated once at the end with accuracy, balanced accuracy, precision, recall, F1, and ROC AUC.
7. A validator agent emits `go`, `fix-first`, or `stop`; the run fails closed if the contract is violated.

## Video

Video is not included. `VIDEO_SCRIPT.md` contains a short capture plan and exact commands.
