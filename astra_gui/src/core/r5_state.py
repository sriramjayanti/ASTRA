"""Small JSON-backed persistence for R5 preferences (language, voice, onboarding).

QSettings can be unavailable in locked-down Windows profiles (AccessError on
the registry), so R5 uses a per-user JSON file instead.  It survives restarts
and works in the packaged desktop app.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


class R5State:
    # Keep preferences next to the checkout so locked-down Windows profiles
    # without registry/home-write access still get persistent R5 settings.
    _path = Path(__file__).resolve().parents[3] / ".astra_r5_state.json"

    @classmethod
    def _read(cls) -> dict:
        try:
            data = json.loads(cls._path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @classmethod
    def _write(cls, data: dict) -> None:
        try:
            cls._path.parent.mkdir(parents=True, exist_ok=True)
            cls._path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @classmethod
    def get(cls, key: str, default: Any = None) -> Any:
        return cls._read().get(key, default)

    @classmethod
    def set(cls, key: str, value: Any) -> None:
        data = cls._read()
        data[key] = value
        cls._write(data)

    @classmethod
    def remove(cls, key: str) -> None:
        data = cls._read()
        if key in data:
            data.pop(key, None)
            cls._write(data)
