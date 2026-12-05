import json
import uuid
from datetime import datetime

import numpy as np

import json_logger


def read_lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def new_logger(tmp_path, monkeypatch, filename):
    monkeypatch.setattr(json_logger, "LOG_DIR", str(tmp_path))
    return json_logger.get_logger(f"test-{uuid.uuid4().hex}", filename)


def test_each_line_is_json_with_typed_fields(tmp_path, monkeypatch):
    log = new_logger(tmp_path, monkeypatch, "test.jsonl")
    log.info("hello", extra={"fields": {
        "event_type": "train_run",
        "metrics": {"f1": np.float64(0.91), "tp": np.int64(7)},
        "flag": np.bool_(True),
        "values": np.array([1, 2, 3]),
    }})

    [entry] = read_lines(tmp_path / "test.jsonl")
    assert entry["message"] == "hello"
    assert entry["level"] == "INFO"
    assert entry["event_type"] == "train_run"
    assert entry["metrics"] == {"f1": 0.91, "tp": 7}
    assert isinstance(entry["metrics"]["f1"], float)
    assert isinstance(entry["metrics"]["tp"], int)
    assert entry["flag"] is True
    assert entry["values"] == [1, 2, 3]
    assert datetime.fromisoformat(entry["timestamp"]).tzinfo is not None


def test_errors_include_the_traceback(tmp_path, monkeypatch):
    log = new_logger(tmp_path, monkeypatch, "errors.jsonl")
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("job failed", extra={"fields": {"event_type": "job_status", "status": "failed"}})

    [entry] = read_lines(tmp_path / "errors.jsonl")
    assert entry["level"] == "ERROR"
    assert entry["status"] == "failed"
    assert "ValueError: boom" in entry["traceback"]
