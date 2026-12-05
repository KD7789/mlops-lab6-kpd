"""Pipeline tests: check what actually ended up in Elasticsearch and Kibana after a run.

They need the stack running and the jobs finished, and they're skipped otherwise.
run_tests.sh puts the test container on the stack's network so it can reach both.
"""
import json
import os
import re
import urllib.error
import urllib.request

import pytest

ES_URL = os.getenv("ES_URL", "http://elasticsearch:9200")
KIBANA_URL = os.getenv("KIBANA_URL", "http://kibana:5601")
NUMBER_TYPES = {"float", "double", "half_float", "scaled_float", "long", "integer"}


def call(url, body=None, method="GET"):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json", "kbn-xsrf": "true"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def search(index, filters, size=1000, sort=None):
    body = {"size": size, "query": {"bool": {"filter": [{"term": {k: v}} for k, v in filters.items()]}}}
    if sort:
        body["sort"] = sort
    return call(f"{ES_URL}/{index}/_search", body, method="POST")["hits"]["hits"]


@pytest.fixture(scope="module")
def run():
    """The latest finished run: its training documents, drift documents and the IDs in ml-alerts."""
    try:
        call(f"{ES_URL}/ml-*/_refresh", method="POST")
    except (urllib.error.URLError, OSError):
        pytest.skip("Elasticsearch isn't reachable: start the stack and run the tests with run_tests.sh")
    try:
        finished = search("ml-app-logs", {"job.keyword": "drift-monitor", "status.keyword": "finished"},
                          size=1, sort=[{"@timestamp": "desc"}])
    except urllib.error.HTTPError:
        finished = []
    if not finished:
        pytest.skip("No finished run yet: wait for the drift monitor to finish")

    model_run_id = finished[0]["_source"]["model_run_id"]
    pipeline_id = model_run_id.rsplit("-run", 1)[0]
    trainer_started = search("ml-app-logs", {"job.keyword": "trainer", "status.keyword": "started",
                                             "pipeline_id.keyword": pipeline_id}, size=1)
    drift_started = search("ml-app-logs", {"job.keyword": "drift-monitor", "status.keyword": "started",
                                           "model_run_id.keyword": model_run_id}, size=1)
    return {
        "runs_planned": trainer_started[0]["_source"]["runs_planned"],
        "batches_planned": drift_started[0]["_source"]["batches_planned"],
        "training": search("ml-training", {"pipeline_id.keyword": pipeline_id}),
        "drift": search("ml-drift", {"model_run_id.keyword": model_run_id}),
        "alert_ids": {hit["_id"] for hit in search("ml-alerts", {})},
    }


def test_every_training_run_is_stored_once(run):
    run_numbers = sorted(hit["_source"]["run_number"] for hit in run["training"])
    assert run_numbers == list(range(1, run["runs_planned"] + 1))


def test_every_drift_batch_is_stored_once(run):
    batches = sorted(hit["_source"]["batch"] for hit in run["drift"])
    assert batches == list(range(1, run["batches_planned"] + 1))


def test_document_ids_are_hashes_of_the_log_lines(run):
    for hit in run["training"] + run["drift"]:
        assert re.fullmatch(r"[0-9a-f]{64}", hit["_id"])


def test_events_keep_their_own_time_and_drop_bookkeeping_fields(run):
    for hit in run["training"] + run["drift"]:
        source = hit["_source"]
        # Logstash removes "timestamp" only when the date filter parsed it into @timestamp
        assert "@timestamp" in source and "timestamp" not in source
        assert not {"agent", "ecs", "input", "host"} & source.keys()
        assert "beats_input_codec_plain_applied" not in source.get("tags", [])


@pytest.mark.parametrize("index, field", [
    ("ml-training", ["metrics", "f1"]),
    ("ml-drift", ["metrics", "f1"]),
    ("ml-drift", ["drift", "share"]),
    ("ml-drift", ["batch"]),
])
def test_numbers_are_stored_as_numbers(run, index, field):
    mapping = call(f"{ES_URL}/{index}/_mapping")[index]["mappings"]
    for name in field:
        mapping = mapping["properties"][name]
    assert mapping["type"] in NUMBER_TYPES


def test_training_alert_rule(run):
    # Same threshold as logstash/logstash.conf
    for hit in run["training"]:
        source = hit["_source"]
        expected = source["metrics"]["f1"] < 0.92
        assert ("alert" in source.get("tags", [])) == expected
        assert (hit["_id"] in run["alert_ids"]) == expected
        if expected:
            assert source["alert_type"] == "low_training_f1"


def test_drift_alert_rules(run):
    # Same thresholds as logstash/logstash.conf
    for hit in run["drift"]:
        source = hit["_source"]
        expected = set()
        if source["drift"]["share"] >= 0.2:
            expected.add("data_drift")
        if source["metrics"]["f1"] < 0.85:
            expected.add("performance_drop")
        alert_type = source.get("alert_type", [])
        actual = {alert_type} if isinstance(alert_type, str) else set(alert_type)
        assert actual == expected
        assert (hit["_id"] in run["alert_ids"]) == bool(expected)


def test_dashboard_is_imported(run):
    found = call(f"{KIBANA_URL}/api/saved_objects/_find?type=dashboard&per_page=100")
    assert "ML Monitorings" in [obj["attributes"]["title"] for obj in found["saved_objects"]]
