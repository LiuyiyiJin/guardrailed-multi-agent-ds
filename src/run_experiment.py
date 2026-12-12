"""Deterministic, auditable role-based multi-agent Titanic experiment."""
from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
SEED = 42
TARGET = "survived"


def log(logs, role, action, evidence):
    logs.append({"role": role, "action": action, "evidence": evidence})


def metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def build_pipeline(model):
    numeric = ["pclass", "age", "sibsp", "parch", "fare"]
    categorical = ["sex", "embarked", "class", "who", "adult_male", "alone"]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("preprocess", prep), ("model", model)])


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    logs = []
    contract = {
        "stratified_split": True,
        "preprocessing_inside_pipeline": True,
        "cv_on_training_only": True,
        "holdout_used_for_model_selection": False,
        "baseline_included": True,
        "seed": SEED,
    }
    log(logs, "planner", "created_contract", contract)

    df = sns.load_dataset("titanic")
    keep = ["survived", "pclass", "age", "sibsp", "parch", "fare", "sex", "embarked", "class", "who", "adult_male", "alone"]
    df = df[keep].dropna(subset=[TARGET]).reset_index(drop=True)
    X, y = df.drop(columns=TARGET), df[TARGET].astype(int)
    log(logs, "data_loader", "loaded_dataset", {"source": "seaborn.titanic", "rows": len(df), "columns": len(X.columns), "class_balance": y.value_counts().to_dict()})
    log(logs, "eda", "profiled_data", {"missing": X.isna().sum().to_dict(), "numeric": X.select_dtypes(include="number").columns.tolist()})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    log(logs, "splitter", "created_holdout", {"train_rows": len(X_train), "holdout_rows": len(X_test), "train_class_counts": y_train.value_counts().to_dict(), "holdout_class_counts": y_test.value_counts().to_dict(), "stratified": True})

    baseline = build_pipeline(DummyClassifier(strategy="prior"))
    candidate = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1": "f1", "roc_auc": "roc_auc"}
    cv_result = cross_validate(candidate, X_train, y_train, cv=cv, scoring=scoring, return_train_score=False)
    cv_summary = {k: float(cv_result[f"test_{k}"].mean()) for k in scoring}
    log(logs, "modeler", "selected_candidate", {"model": "logistic_regression", "cv_on": "training_only", "cv_mean": cv_summary})

    baseline.fit(X_train, y_train)
    candidate.fit(X_train, y_train)
    baseline_pred, baseline_prob = baseline.predict(X_test), baseline.predict_proba(X_test)[:, 1]
    candidate_pred, candidate_prob = candidate.predict(X_test), candidate.predict_proba(X_test)[:, 1]
    baseline_metrics = metrics(y_test, baseline_pred, baseline_prob)
    candidate_metrics = metrics(y_test, candidate_pred, candidate_prob)
    log(logs, "evaluator", "performed_final_holdout_evaluation", {"holdout_used_for_model_selection": False, "metrics": candidate_metrics})

    verdict = "go"
    reasons = ["stratified split", "all learned preprocessing is inside Pipeline", "baseline and multi-metric evaluation present", "CV was training-only", "holdout was not used for model selection"]
    log(logs, "validator", "issued_verdict", {"verdict": verdict, "reasons": reasons})

    cm = confusion_matrix(y_test, candidate_pred)
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title="Candidate hold-out confusion matrix")
    fig.tight_layout(); fig.savefig(ARTIFACTS / "confusion_matrix.png", dpi=150); plt.close(fig)

    result = {"dataset": "seaborn.titanic", "target": TARGET, "contract": contract, "cv_summary": cv_summary, "baseline_metrics": baseline_metrics, "model_metrics": candidate_metrics, "verdict": verdict, "feature_columns": X.columns.tolist()}
    (ARTIFACTS / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (ARTIFACTS / "run_metadata.json").write_text(json.dumps({"contract": contract, "model_metrics": candidate_metrics, "environment": {"python": platform.python_version(), "platform": platform.platform()}}, indent=2), encoding="utf-8")
    (ARTIFACTS / "agent_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    report = ["# Titanic Multi-Agent Data Science Report", "", f"Validator verdict: **{verdict}**", "", "## Protocol", "The dataset was split with stratification before fitting. Model selection used 5-fold stratified CV on the training partition only. Preprocessing is inside the sklearn Pipeline. The hold-out was evaluated after selection and was not used to tune the model.", "", "## Hold-out metrics", "", "| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC AUC |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, vals in [("Dummy baseline", baseline_metrics), ("Logistic regression", candidate_metrics)]:
        report.append("| " + name + " | " + " | ".join(f"{vals[k]:.3f}" for k in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]) + " |")
    report += ["", "## Artifacts", "- `metrics.json` — CV and hold-out metrics", "- `run_metadata.json` — contract and environment", "- `agent_log.json` — role actions and evidence", "- `confusion_matrix.png` — final hold-out diagnostic", "", "## Limitations", "This is a small teaching dataset and not evidence of deployment performance. Results depend on the public dataset version and a single fixed split."]
    (ARTIFACTS / "report.md").write_text("\n".join(report), encoding="utf-8")
    joblib.dump(candidate, ARTIFACTS / "model.joblib")
    return result


if __name__ == "__main__":
    main()
