"""Automated tests for Phase-2 R4: RBAC (403), Input Validation, Rate Limiting (429), Secrets & Audit Log."""

import os
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

# Test-only configuration; production values live in the gitignored .env.
os.environ.setdefault("ASTRA_JWT_SECRET", "test-only-jwt-secret-not-for-production-0123456789")
os.environ.setdefault("ASTRA_ANALYST_PASSWORD", "Analyst!2026")
os.environ.setdefault("ASTRA_ADMIN_PASSWORD", "Admin!2026")

from phase2.api import create_app


def _make_client(tmp_path: Path, rpm: int = 20, login_rpm: int = 10) -> TestClient:
    cap_dir = tmp_path / "captures"
    cap_dir.mkdir()
    np.save(cap_dir / "sample.npy", np.ones(2048, dtype=np.complex64))
    app = create_app(
        capture_root=cap_dir,
        export_root=tmp_path / "exports",
        audit_log_path=tmp_path / "audit.jsonl",
        rate_limit_per_min=rpm,
        login_rate_limit_per_min=login_rpm,
    )
    return TestClient(app)


def test_r4_rbac_403_validation_and_audit(tmp_path: Path):
    client = _make_client(tmp_path)

    # Login as analyst & admin
    r_a = client.post("/auth/login", json={"username": "analyst", "password": "Analyst!2026"})
    assert r_a.status_code == 200
    tok_analyst = r_a.json()["access_token"]
    assert "password" not in r_a.json()["user"] and "password_hash" not in r_a.json()["user"]

    r_adm = client.post("/auth/login", json={"username": "admin", "password": "Admin!2026"})
    assert r_adm.status_code == 200
    tok_admin = r_adm.json()["access_token"]

    # Analyst forbidden (403) on admin endpoints
    assert client.get("/api/audit-logs", headers={"Authorization": f"Bearer {tok_analyst}"}).status_code == 403
    assert client.post("/api/batch", json={"input_dir": "captures", "limit": 5}, headers={"Authorization": f"Bearer {tok_analyst}"}).status_code == 403

    # Input validation blocks traversal (422)
    bad = client.post("/api/analyze", json={"capture_file": "../secret.npy"}, headers={"Authorization": f"Bearer {tok_analyst}"})
    assert bad.status_code == 422

    # Analyst can analyze & export report
    ok = client.post("/api/analyze", json={"capture_file": "sample.npy", "fast_triage": True}, headers={"Authorization": f"Bearer {tok_analyst}"})
    assert ok.status_code == 200

    # Admin can view audit log and sees analyst + admin actions
    aud = client.get("/api/audit-logs", headers={"Authorization": f"Bearer {tok_admin}"})
    assert aud.status_code == 200
    actions = [e["action"] for e in aud.json()["entries"]]
    assert "LOGIN_SUCCESS" in actions and "ANALYZE_CAPTURE" in actions and "AUDIT_VIEW" in actions


def test_r4_rate_limit_returns_429(tmp_path: Path):
    client = _make_client(tmp_path, rpm=2, login_rpm=2)
    assert client.post("/auth/login", json={"username": "analyst", "password": "wrong"}).status_code == 401
    assert client.post("/auth/login", json={"username": "analyst", "password": "wrong"}).status_code == 401
    third = client.post("/auth/login", json={"username": "analyst", "password": "wrong"})
    assert third.status_code == 429
    assert "Retry-After" in third.headers
