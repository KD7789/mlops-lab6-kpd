"""Logger that writes one JSON object per line (JSON Lines).

Filebeat ships these lines to Logstash, and Logstash parses them with its json
filter, so every field arrives in Elasticsearch already typed (numbers stay numbers).

Extra structured fields are passed like this:
    log.info("Run finished", extra={"fields": {"event_type": "train_run", "metrics": {...}}})
"""
import json
import logging
import os
from datetime import datetime, timezone

LOG_DIR = os.getenv("LOG_DIR", "logs")


def _to_builtin(value):
    # numpy ints/bools/arrays are not JSON serializable by default
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


class JsonLinesFormatter(logging.Formatter):
    def format(self, record):
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="microseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=_to_builtin)


def get_logger(name, filename):
    """Log to LOG_DIR/<filename> as JSON Lines and to the console as plain text."""
    os.makedirs(LOG_DIR, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        file_handler = logging.FileHandler(os.path.join(LOG_DIR, filename))
        file_handler.setFormatter(JsonLinesFormatter())

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger
