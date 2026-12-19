"""
ASTRA Phase-2 R4: Persistent Audit Logger with sensitive-field redaction.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


SENSITIVE_KEYS = {
    "password",
    "password_hash",
    "secret",
    "jwt",
    "token",
    "access_token",
    "api_key",
    "authorization",
}


def redact_sensitive(obj: Any) -> Any:
    """Recursively redacts sensitive fields from dicts/lists before logging or returning."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in SENSITIVE_KEYS:
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_sensitive(v)
        return out
    if isinstance(obj, list):
        return [redact_sensitive(x) for x in obj]
    return obj


class AuditLogger:
    """Append-only JSONL audit log for critical ASTRA actions."""

    def __init__(self, log_path: str | Path = "docs/audit_log.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(
        self,
        user: str,
        role: str,
        action: str,
        resource: str = "",
        status_code: int = 200,
        detail: str = "",
    ) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user": str(user),
            "role": str(role),
            "action": str(action),
            "resource": str(resource),
            "status_code": int(status_code),
            "detail": str(detail)[:256],
        }
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def read_entries(self, limit: int = 100) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        with self._lock:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        entries: List[Dict[str, Any]] = []
        for line in lines[-max(1, limit):]:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return list(reversed(entries))
