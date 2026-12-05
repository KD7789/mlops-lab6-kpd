import json
import os

import numpy as np
import pytest

import drift_detection as dd
import train_model


@pytest.fixture(scope="module")
def data():
    X_ref, X_prod, y_prod, feature_names = dd.load_split()
    drift_idx = [feature_names.index(name) for name in dd.DRIFT_FEATURES]
    return X_ref, X_prod, y_prod, feature_names, drift_idx


def test_batches_keep_the_reference_class_mix(data):
    _, X_prod, y_prod, _, _ = data
    rng = np.random.default_rng(0)
    for _ in range(5):
        _, y_batch = dd.sample_batch(rng, X_prod, y_prod)
        assert len(y_batch) == 60
        assert y_batch.sum() == 22  # malignant cases in every batch


def test_severity_ramps_from_zero_to_one():
    severities = [dd.severity_for(batch) for batch in range(1, dd.BATCHES + 1)]
    assert all(s == 0 for s in severities[:dd.DRIFT_START_BATCH - 1])
    assert severities[-1] == 1.0
    assert severities == sorted(severities)


def test_clean_batches_show_no_drift(data):
    X_ref, X_prod, y_prod, feature_names, _ = data
    rng = np.random.default_rng(dd.SEED)
    for _ in range(dd.DRIFT_START_BATCH - 1):
        X_batch, _ = dd.sample_batch(rng, X_prod, y_prod)
        drifted, _, _ = dd.ks_drift(X_ref, X_batch, feature_names)
        assert drifted == []


def test_full_drift_flags_exactly_the_size_features(data):
    X_ref, X_prod, y_prod, feature_names, drift_idx = data
    X_batch, _ = dd.sample_batch(np.random.default_rng(dd.SEED), X_prod, y_prod)
    drifted, _, _ = dd.ks_drift(X_ref, dd.inject_drift(X_batch, drift_idx, 1.0), feature_names)
    assert sorted(drifted) == sorted(dd.DRIFT_FEATURES)


def test_drift_is_caught_before_performance_drops(tmp_path, monkeypatch):
    # Train the model first (the drift monitor loads it), then run all the batches with no waiting
    monkeypatch.setattr(train_model, "INTERVAL_SECONDS", 0)
    monkeypatch.setattr(train_model, "MODEL_DIR", str(tmp_path))
    train_model.main()
    monkeypatch.setattr(dd, "INTERVAL_SECONDS", 0)
    monkeypatch.setattr(dd, "MODEL_PATH", str(tmp_path / "model.joblib"))
    dd.main()

    with open(os.path.join(os.environ["LOG_DIR"], "drift.jsonl")) as f:
        batches = [e for e in map(json.loads, f) if e["event_type"] == "drift_batch"][-dd.BATCHES:]
    # Same thresholds as the alert rules in logstash/logstash.conf
    first_drift_alert = next(b["batch"] for b in batches if b["drift"]["share"] >= 0.2)
    first_f1_alert = next(b["batch"] for b in batches if b["metrics"]["f1"] < 0.85)
    assert first_drift_alert < first_f1_alert
