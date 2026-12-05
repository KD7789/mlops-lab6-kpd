import json
import os

import joblib
from sklearn.ensemble import RandomForestClassifier

import train_model

# Validation F1 of the 6 runs in the sweep. The seeds are fixed, so they're the same on every machine.
EXPECTED_F1 = [0.9333, 0.9167, 0.9444, 0.9722, 0.9444, 0.9296]


def test_reference_split_and_positive_class():
    X_ref, y_ref, feature_names = train_model.load_reference_data()
    assert X_ref.shape == (398, 30)
    assert len(feature_names) == 30
    # malignant (the positive class) is about 37% of the samples
    assert 0.35 < y_ref.mean() < 0.40


def test_evaluate_metrics_add_up():
    X_ref, y_ref, _ = train_model.load_reference_data()
    model = RandomForestClassifier(n_estimators=25, max_depth=3, random_state=0).fit(X_ref, y_ref)
    m = train_model.evaluate(model, X_ref, y_ref)
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == len(y_ref)
    assert m["fpr"] == round(m["fp"] / (m["fp"] + m["tn"]), 4)
    assert m["fnr"] == round(m["fn"] / (m["fn"] + m["tp"]), 4)
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= m[name] <= 1.0


def test_training_job_logs_every_run_and_saves_the_best(tmp_path, monkeypatch):
    monkeypatch.setattr(train_model, "INTERVAL_SECONDS", 0)
    monkeypatch.setattr(train_model, "MODEL_DIR", str(tmp_path))
    train_model.main()

    with open(os.path.join(os.environ["LOG_DIR"], "training.jsonl")) as f:
        events = [json.loads(line) for line in f]
    runs = [e for e in events if e["event_type"] == "train_run"][-6:]
    assert [r["metrics"]["f1"] for r in runs] == EXPECTED_F1

    bundle = joblib.load(tmp_path / "model.joblib")
    assert bundle["run_id"] == runs[3]["run_id"]
    assert bundle["params"] == {"n_estimators": 200, "max_depth": None}
