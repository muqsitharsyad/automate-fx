"""One bounded, terminal decision per scheduled pair/timeframe."""
import json
import os
import tempfile
from collections import Counter
from datetime import datetime
from uuid import uuid4


class DecisionScan:
    def __init__(self, pairs, timeframes):
        self.scan_id = uuid4().hex
        self.started_at = datetime.now().isoformat()
        self.rows = {(p, tf): {"pair": p, "timeframe": tf, "status": "pending", "reason": "not_evaluated"}
                     for p in pairs for tf in timeframes}

    def record(self, pair, timeframe, status, reason, **evidence):
        key = (pair, timeframe)
        if key in self.rows:
            self.rows[key] = {"pair": pair, "timeframe": timeframe, "status": status,
                              "reason": reason, **evidence}

    def pause(self, reason):
        for pair, tf in self.rows:
            self.record(pair, tf, "paused", reason)

    def finish(self, path):
        for row in self.rows.values():
            if row["status"] == "pending":
                row.update(status="error", reason="not_completed")
        result = {"scan_id": self.scan_id, "started_at": self.started_at,
                  "completed_at": datetime.now().isoformat(), "complete": True,
                  "scheduled": len(self.rows),
                  "counts": dict(Counter(row["status"] for row in self.rows.values())),
                  "decisions": list(self.rows.values())}
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(result, f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        return result
