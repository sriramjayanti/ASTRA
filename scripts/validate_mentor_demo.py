"""Validate the ASTRA Mentor Connect 02 demonstration environment.

Checks runtime dependencies, deployed checkpoints (existence + SHA-256 against
models/model_manifest.json), genuine OTA recording provenance, and available
verification artifacts.  This script performs *file/import validation only*:
it does not retrain models or run the benchmark, so startup stays fast.

Exit codes:
  0  all required runtime components are ready (missing artifacts are warnings)
  1  a required dependency, checkpoint, or hash check failed
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    report: Dict[str, Any] = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "root": str(ROOT),
        "warnings": [],
        "errors": [],
        "dependencies": {},
        "checkpoints": [],
        "artifacts": {},
        "recordings": {},
        "sdr": {},
    }
    errors: List[str] = report["errors"]
    warnings: List[str] = report["warnings"]

    # 1. Runtime dependencies -------------------------------------------------
    required_modules = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("torch", "torch"),
        ("PySide6", "PySide6"),
        ("pyqtgraph", "pyqtgraph"),
        ("matplotlib", "matplotlib"),
        ("xgboost", "xgboost"),
        ("sklearn", "scikit-learn"),
        ("joblib", "joblib"),
        ("yaml", "PyYAML"),
    ]
    optional_modules = [
        ("httpx", "httpx"),
        ("websockets", "websockets"),
        ("rtlsdr", "pyrtlsdr (RTL-SDR)"),
        ("sigmf", "sigmf"),
    ]
    for mod, label in required_modules:
        ok = importlib.util.find_spec(mod) is not None
        report["dependencies"][label] = ok
        if not ok:
            errors.append(f"Missing required dependency: {label} ({mod})")
    for mod, label in optional_modules:
        ok = importlib.util.find_spec(mod) is not None
        report["dependencies"][label] = ok
        if not ok:
            warnings.append(f"Optional dependency not installed: {label}")

    try:
        import torch

        report["cuda_available"] = bool(torch.cuda.is_available())
        report["torch_version"] = torch.__version__
        report["cuda_device"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
    except Exception as exc:  # pragma: no cover - import already checked
        errors.append(f"Torch runtime check failed: {exc}")

    # 2. Checkpoints + manifest hashes ---------------------------------------
    manifest_path = ROOT / "models" / "model_manifest.json"
    manifest: Dict[str, Any] = {}
    if not manifest_path.is_file():
        errors.append("Missing models/model_manifest.json")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Cannot parse models/model_manifest.json: {exc}")

    required_models = [
        "astra_resnet1d_v2",
        "astra_spectrogram_cnn_v2",
        "fusion",
        "symbol_rate_ranker",
        "pipeline_scorer_xgb",
    ]
    model_entries = manifest.get("models", {})
    for model_id in required_models:
        entry = model_entries.get(model_id, {})
        ckpt = entry.get("checkpoint_path")
        if not ckpt and model_id == "fusion":
            ckpt = entry.get("config_path")
            # fusion is a config + calibration; verify both
            for key in ("config_path", "calibration_path"):
                p = ROOT / str(entry.get(key, ""))
                ok = p.is_file()
                report["checkpoints"].append({
                    "model": model_id,
                    "file": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                    "exists": ok,
                    "sha256_expected": entry.get("calibration_sha256") if key == "calibration_path" else None,
                    "sha256_actual": sha256_file(p) if ok else None,
                })
                if not ok:
                    errors.append(f"Missing required fusion component: {entry.get(key)}")
            continue
        if not ckpt:
            errors.append(f"Manifest missing checkpoint path for {model_id}")
            continue
        path = ROOT / str(ckpt)
        ok = path.is_file()
        actual = sha256_file(path) if ok else None
        expected = entry.get("sha256")
        hash_ok = bool(ok and expected and actual == expected)
        report["checkpoints"].append({
            "model": model_id,
            "file": str(ckpt),
            "exists": ok,
            "sha256_expected": expected,
            "sha256_actual": actual,
            "hash_match": hash_ok,
        })
        if not ok:
            errors.append(f"Missing required checkpoint: {ckpt}")
        elif expected and not hash_ok:
            errors.append(
                f"Checkpoint SHA-256 mismatch for {model_id}: expected {expected[:12]}..., got {str(actual)[:12]}..."
            )

    # 3. Optional recording provenance ----------------------------------------
    rec_manifest_path = ROOT / "recordings" / "ota" / "manifest.json"
    if rec_manifest_path.is_file():
        try:
            rec = json.loads(rec_manifest_path.read_text(encoding="utf-8"))
            entries = rec.get("recordings", rec if isinstance(rec, list) else [])
            verified = 0
            for entry in entries if isinstance(entries, list) else []:
                p = entry.get("path") or entry.get("file") or entry.get("local_path")
                if not p:
                    continue
                fp = ROOT / str(p)
                good = fp.is_file()
                if good:
                    verified += 1
                report["recordings"][str(p)] = good
            report["recordings"]["_count"] = verified
            if verified < 3:
                warnings.append(
                    f"Only {verified} declared OTA recording(s) available (R1.4 needs 3 distinct real transmissions)."
                )
        except Exception as exc:
            warnings.append(f"Cannot parse recordings/ota/manifest.json: {exc}")
    else:
        warnings.append("No recordings/ota/manifest.json found; R1 OTA replay evidence unavailable.")

    # 4. Verification artifacts ----------------------------------------------
    artifact_files = {
        "r1_measurements": "outputs/mentor_demo/r1_measurements.json",
        "r2_benchmark_official": "outputs/mentor_demo/r2_benchmark_official.json",
        "requirements": "outputs/mentor_demo/requirements.json",
    }
    for key, rel in artifact_files.items():
        p = ROOT / rel
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                report["artifacts"][key] = {
                    "path": rel,
                    "exists": True,
                    "bytes": p.stat().st_size,
                    "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
                    "keys": sorted(list(data.keys()))[:20] if isinstance(data, dict) else [],
                }
            except Exception as exc:
                report["artifacts"][key] = {"path": rel, "exists": False, "error": str(exc)}
                warnings.append(f"Unreadable artifact {rel}: {exc}")
        else:
            report["artifacts"][key] = {"path": rel, "exists": False}
            warnings.append(
                f"Artifact not generated yet: {rel} — the UI will show honest NOT TESTED states until it exists."
            )

    # 5. SDR availability (report only; never fabricate a device) -------------
    report["sdr"] = {
        "rtlsdr_python_module": importlib.util.find_spec("rtlsdr") is not None,
        "hardware_verified": False,
        "note": "No RTL-SDR/SoapySDR device will be assumed. Live SDR mode requires an actually attached receiver; OTA replay uses declared recordings.",
    }

    report["ready_for_launch"] = len(errors) == 0

    out_dir = ROOT / "outputs" / "mentor_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "startup_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("=" * 74)
    print(" ASTRA MENTOR CONNECT 02 — STARTUP VALIDATION")
    print("=" * 74)
    print(f"Python {report['python']} | torch {report.get('torch_version', '?')} | CUDA {report.get('cuda_available')}")
    print(f"Checkpoints validated: {sum(1 for c in report['checkpoints'] if c.get('exists'))}/{len(report['checkpoints'])}")
    print(f"Artifacts: " + ", ".join(f"{k}={'OK' if v.get('exists') else 'MISSING'}" for k, v in report["artifacts"].items()))
    print(f"Declared OTA recordings: {report['recordings'].get('_count', 0)}")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  [WARN] {w}")
    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  [ERROR] {e}")
        print("\nNot ready for launch. Fix the errors above.")
    else:
        print("\nAll required runtime components are ready.")
    print(f"Report: outputs/mentor_demo/startup_validation.json")
    print("=" * 74)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
