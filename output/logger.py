"""
JSON-lines event logger.
"""
import json
from pathlib import Path


class EventLogger:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def log_alert(self, alert: dict) -> None:
        self._fh.write(json.dumps(alert) + "\n")
        self._fh.flush()
        print(f"[ALERT] {alert['zone_name']} count={alert['measured_count']} "
              f"threshold={alert['threshold']} t={alert['timestamp']:.1f}s")

    def close(self):
        self._fh.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
