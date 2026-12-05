"""Drift monitor.

Streams batches from the held-out 'production' data through the model saved by
train_model.py. From DRIFT_START_BATCH on, it injects a gradually growing
calibration drift (all size measurements read larger), then runs a two-sample
Kolmogorov-Smirnov test on every feature against the reference (training) data.

Each batch logs one structured "drift_batch" event (drift stats + model metrics)
as JSON Lines. Alerting decisions are made later, in the Logstash pipeline.
"""
import os
import sys
import time

import joblib
import numpy as np
from scipy.stats import ks_2samp
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from json_logger import get_logger

BATCHES = int(os.getenv("DRIFT_BATCHES", "20"))
BATCH_SIZE = int(os.getenv("DRIFT_BATCH_SIZE", "60"))
INTERVAL_SECONDS = float(os.getenv("DRIFT_INTERVAL_SECONDS", "10"))
DRIFT_START_BATCH = int(os.getenv("DRIFT_START_BATCH", "8"))
MAX_SCALE = float(os.getenv("DRIFT_MAX_SCALE", "1.6"))  # size features end up 60% larger
P_VALUE_THRESHOLD = float(os.getenv("KS_P_VALUE", "0.01"))
SEED = int(os.getenv("DRIFT_SEED", "7"))
MODEL_PATH = os.path.join(os.getenv("MODEL_DIR", "models"), "model.joblib")
SPLIT_SEED = 42  # must match train_model.py

# Simulated calibration change in the imaging system: every size measurement reads larger
DRIFT_FEATURES = [
    "mean radius", "mean perimeter", "mean area",
    "radius error", "perimeter error", "area error",
    "worst radius", "worst perimeter", "worst area",
]

log = get_logger("drift-monitor", "drift.jsonl")


def load_split():
    data = load_breast_cancer()
    X = data.data
    y = (data.target == 0).astype(int)
    X_ref, X_prod, _, y_prod = train_test_split(X, y, test_size=0.3, random_state=SPLIT_SEED, stratify=y)
    return X_ref, X_prod, y_prod, list(data.feature_names)


def sample_batch(rng, X_prod, y_prod):
    """Stratified sample without replacement, so the class mix matches the reference data
    and the KS test reacts to feature drift instead of random class imbalance."""
    pos = np.where(y_prod == 1)[0]
    neg = np.where(y_prod == 0)[0]
    n_pos = round(BATCH_SIZE * y_prod.mean())
    rows = np.concatenate([rng.choice(pos, n_pos, replace=False),
                           rng.choice(neg, BATCH_SIZE - n_pos, replace=False)])
    return X_prod[rows].copy(), y_prod[rows]


def severity_for(batch):
    """0 before DRIFT_START_BATCH, then ramps up to 1 at the last batch."""
    if batch < DRIFT_START_BATCH:
        return 0.0
    return min(1.0, (batch - DRIFT_START_BATCH + 1) / max(1, BATCHES - DRIFT_START_BATCH + 1))


def inject_drift(X_batch, drift_idx, severity):
    """Simulated calibration drift: the size features read larger (up to MAX_SCALE at severity 1)."""
    X = X_batch.copy()
    X[:, drift_idx] *= 1 + severity * (MAX_SCALE - 1)
    return X


def ks_drift(X_ref, X_batch, feature_names):
    """Two-sample KS test per feature: batch vs reference data. Returns the drifted features and the stats."""
    results = [ks_2samp(X_ref[:, j], X_batch[:, j]) for j in range(X_ref.shape[1])]
    p_values = np.array([r.pvalue for r in results])
    ks_stats = np.array([r.statistic for r in results])
    drifted = [feature_names[j] for j in np.where(p_values < P_VALUE_THRESHOLD)[0]]
    return drifted, ks_stats, p_values


def batch_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(float(fp / (fp + tn)), 4) if (fp + tn) else 0.0,
        "fnr": round(float(fn / (fn + tp)), 4) if (fn + tp) else 0.0,
    }


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run train_model.py first.")

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    X_ref, X_prod, y_prod, feature_names = load_split()
    drift_idx = [feature_names.index(name) for name in DRIFT_FEATURES]
    rng = np.random.default_rng(SEED)

    log.info("Drift monitor started", extra={"fields": {
        "event_type": "job_status", "job": "drift-monitor", "status": "started",
        "model_run_id": bundle["run_id"], "batches_planned": BATCHES,
        "batch_size": BATCH_SIZE, "drift_start_batch": DRIFT_START_BATCH}})

    for batch in range(1, BATCHES + 1):
        X_batch, y_batch = sample_batch(rng, X_prod, y_prod)

        # Gradual drift: severity ramps from 0 to 1 between DRIFT_START_BATCH and the last batch
        severity = severity_for(batch)
        if severity > 0:
            X_batch = inject_drift(X_batch, drift_idx, severity)

        # Two-sample KS test per feature: batch vs reference (training) data
        drifted, ks_stats, p_values = ks_drift(X_ref, X_batch, feature_names)
        share = len(drifted) / len(feature_names)

        metrics = batch_metrics(y_batch, model.predict(X_batch))
        level = log.warning if drifted else log.info
        level(f"Batch {batch}/{BATCHES}: {len(drifted)}/{len(feature_names)} features drifted, F1={metrics['f1']:.4f}",
              extra={"fields": {
                  "event_type": "drift_batch", "batch": batch, "batch_size": BATCH_SIZE,
                  "model_run_id": bundle["run_id"], "injected_severity": round(severity, 3),
                  "drift": {
                      "n_features": len(feature_names), "n_drifted": len(drifted),
                      "share": round(share, 4), "drifted_features": drifted,
                      "max_ks_stat": round(float(ks_stats.max()), 4),
                      "min_p_value": float(p_values.min()),
                  },
                  "metrics": metrics}})

        if batch < BATCHES:
            time.sleep(INTERVAL_SECONDS)

    log.info("Drift monitor finished", extra={"fields": {
        "event_type": "job_status", "job": "drift-monitor", "status": "finished",
        "model_run_id": bundle["run_id"]}})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log.exception("Drift monitor failed", extra={"fields": {
            "event_type": "job_status", "job": "drift-monitor", "status": "failed", "error": str(exc)}})
        sys.exit(1)
