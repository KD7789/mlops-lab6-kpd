"""Training job.

Trains a small sweep of RandomForest configs on the breast cancer dataset and logs
one structured "train_run" event per run (params + metrics) as JSON Lines.
The best config is retrained on all reference data and saved for drift_detection.py.
"""
import os
import sys
import time
import uuid

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from json_logger import get_logger

RUNS = int(os.getenv("TRAIN_RUNS", "6"))
INTERVAL_SECONDS = float(os.getenv("TRAIN_INTERVAL_SECONDS", "15"))
MODEL_DIR = os.getenv("MODEL_DIR", "models")
SPLIT_SEED = 42  # drift_detection.py reproduces the same reference/production split

# One config per run (cycles if TRAIN_RUNS is larger than the list)
PARAM_SWEEP = [
    {"n_estimators": 25, "max_depth": 2},
    {"n_estimators": 50, "max_depth": 4},
    {"n_estimators": 100, "max_depth": 6},
    {"n_estimators": 200, "max_depth": None},
    {"n_estimators": 100, "max_depth": 3},
    {"n_estimators": 300, "max_depth": 8},
]

log = get_logger("trainer", "training.jsonl")


def load_reference_data():
    """70% of the data is the reference (training) set; the other 30% is held out
    as 'production' data that the drift monitor streams. Malignant = positive class."""
    data = load_breast_cancer()
    X = data.data
    y = (data.target == 0).astype(int)
    X_ref, _, y_ref, _ = train_test_split(X, y, test_size=0.3, random_state=SPLIT_SEED, stratify=y)
    return X_ref, y_ref, list(data.feature_names)


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "fpr": round(float(fp / (fp + tn)), 4) if (fp + tn) else 0.0,
        "fnr": round(float(fn / (fn + tp)), 4) if (fn + tp) else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    pipeline_id = uuid.uuid4().hex[:8]
    X_ref, y_ref, feature_names = load_reference_data()

    log.info("Training job started", extra={"fields": {
        "event_type": "job_status", "job": "trainer", "status": "started",
        "pipeline_id": pipeline_id, "dataset": "breast_cancer",
        "n_samples": len(X_ref), "n_features": len(feature_names), "runs_planned": RUNS}})

    best = None
    for run in range(1, RUNS + 1):
        params = PARAM_SWEEP[(run - 1) % len(PARAM_SWEEP)]
        run_id = f"{pipeline_id}-run{run}"
        X_train, X_val, y_train, y_val = train_test_split(
            X_ref, y_ref, test_size=0.25, random_state=run, stratify=y_ref)

        model = RandomForestClassifier(random_state=run, n_jobs=-1, **params)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = round(time.perf_counter() - start, 3)
        metrics = evaluate(model, X_val, y_val)

        log.info(f"Run {run}/{RUNS} finished: F1={metrics['f1']:.4f} params={params}", extra={"fields": {
            "event_type": "train_run", "pipeline_id": pipeline_id, "run_id": run_id,
            "run_number": run, "model": "RandomForestClassifier", "params": params,
            "metrics": metrics, "train_seconds": train_seconds,
            "n_train": len(X_train), "n_val": len(X_val)}})

        if best is None or metrics["f1"] > best["metrics"]["f1"]:
            best = {"run_id": run_id, "params": params, "metrics": metrics}

        if run < RUNS:
            time.sleep(INTERVAL_SECONDS)

    # Retrain the best config on all reference data and save it for the drift monitor
    final_model = RandomForestClassifier(random_state=SPLIT_SEED, n_jobs=-1, **best["params"])
    final_model.fit(X_ref, y_ref)
    model_path = os.path.join(MODEL_DIR, "model.joblib")
    joblib.dump({"model": final_model, "run_id": best["run_id"], "params": best["params"],
                 "feature_names": feature_names}, model_path)

    log.info(f"Best model saved from {best['run_id']} (F1={best['metrics']['f1']:.4f})", extra={"fields": {
        "event_type": "model_saved", "pipeline_id": pipeline_id, "run_id": best["run_id"],
        "params": best["params"], "metrics": best["metrics"], "model_path": model_path}})
    log.info("Training job finished", extra={"fields": {
        "event_type": "job_status", "job": "trainer", "status": "finished",
        "pipeline_id": pipeline_id}})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log.exception("Training job failed", extra={"fields": {
            "event_type": "job_status", "job": "trainer", "status": "failed", "error": str(exc)}})
        sys.exit(1)
