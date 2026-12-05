"""Shared test setup.

The tests write their logs and models to a temporary folder, so running them never adds
lines to the real logs/ folder that Filebeat ships to Elasticsearch.
"""
import os
import sys
import tempfile

_tmp = tempfile.mkdtemp(prefix="lab6-tests-")
os.environ["LOG_DIR"] = os.path.join(_tmp, "logs")
os.environ["MODEL_DIR"] = os.path.join(_tmp, "models")

# Make the ML modules (one folder up) importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
