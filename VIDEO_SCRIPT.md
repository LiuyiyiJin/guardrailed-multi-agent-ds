# Video capture script (not included)

Suggested 3–5 minute recording:

1. Show the repository tree and the six `skills/*/SKILL.md` files.
2. Open `src/run_experiment.py` and point out split-before-fit, `Pipeline`, baseline, multi-metric evaluation, and the validator verdict.
3. Run `python -m src.run_experiment` and show the agent log.
4. Open `artifacts/report.md`, `artifacts/metrics.json`, and the generated plots.
5. Run `pytest -q` and show all tests passing.
6. Explain that the final test set is never used for model selection.
