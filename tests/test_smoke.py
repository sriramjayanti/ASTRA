"""Fast repository smoke tests for CI/CD and judge verification.

Designed to run in a few seconds without requiring GUI display, live SDR
hardware, or external network access.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "module_name",
    [
        "astra_config.loader",
        "astra_cli.main",
        "astra_cli.doctor",
        "astra_candidate_engine",
        "astra_demodulation",
        "astra_explainability",
        "astra_fec",
        "astra_fusion",
        "astra_interleaver",
        "astra_symbol_rate",
        "astra_synchronization",
        "astra_synthetic",
        "astra_validation",
    ],
)
def test_core_package_imports(module_name: str) -> None:
    """Every core ASTRA pipeline package must import cleanly."""
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_config_directory_validates() -> None:
    """All YAML configuration files in configs/ must pass schema validation."""
    from astra_config.loader import validate_config_dir

    result = validate_config_dir(ROOT_DIR / "configs")
    assert result.get("valid") is True, f"Config validation failed: {result}"
    assert result.get("files_checked", 0) > 0


def test_model_manifest_and_required_artifacts_exist() -> None:
    """models/model_manifest.json must parse and all required artifacts must exist."""
    manifest_path = ROOT_DIR / "models" / "model_manifest.json"
    assert manifest_path.is_file(), "models/model_manifest.json is missing"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest.get("models", {})
    assert len(models) >= 5

    path_fields = (
        "checkpoint_path",
        "config_path",
        "calibration_path",
        "calibrator_path",
        "metadata_path",
    )
    for name, entry in models.items():
        if not entry.get("required", False):
            continue
        for field in path_fields:
            rel = entry.get(field)
            if rel:
                assert (ROOT_DIR / rel).is_file(), (
                    f"Required artifact missing for {name}.{field}: {rel}"
                )


def test_i18n_locales_have_matching_keys() -> None:
    """R5 English, Telugu, and Hindi locales must parse and share identical keys."""
    i18n_dir = ROOT_DIR / "astra_gui" / "i18n"
    locales = {}
    for lang in ("en", "te", "hi"):
        path = i18n_dir / f"{lang}.json"
        assert path.is_file(), f"Missing locale file: {path}"
        locales[lang] = json.loads(path.read_text(encoding="utf-8"))
        assert "phrases" in locales[lang] and "keys" in locales[lang]

    en_keys = set(locales["en"]["keys"].keys())
    assert len(locales["en"]["phrases"]) > 0
    for lang in ("te", "hi"):
        assert len(locales[lang]["phrases"]) > 0, f"Empty phrases in {lang}.json"
        assert set(locales[lang]["keys"].keys()) == en_keys, (
            f"Dot-key mismatch in {lang}.json"
        )


def test_mentor_requirements_artifact_verified() -> None:
    """Authoritative R1/R2 requirements ledger must report 8/8 VERIFIED, 0 FAILED."""
    req_path = ROOT_DIR / "outputs" / "mentor_demo" / "requirements.json"
    assert req_path.is_file(), "outputs/mentor_demo/requirements.json is missing"

    data = json.loads(req_path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    assert summary.get("total") == 8
    assert summary.get("verified") == 8
    assert summary.get("failed") == 0


def test_cli_help_entrypoint() -> None:
    """astra_cli.main --help must exit cleanly with usage output."""
    proc = subprocess.run(
        [sys.executable, "-m", "astra_cli.main", "--help"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout.lower() or "astra" in proc.stdout.lower()
