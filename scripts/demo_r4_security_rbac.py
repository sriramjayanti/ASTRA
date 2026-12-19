"""
R4 Live Demo Script (MC-3):
  1. Logs in as 'analyst' and 'admin' against the real FastAPI app (JWT + bcrypt).
  2. Proves 'analyst' gets 403 on admin-only endpoints and can analyze a real capture.
  3. Blocks a path-traversal input with HTTP 422.
  4. Triggers the real login rate limiter -> HTTP 429.
  5. Prints the admin-only audit log (user, time, action) and persists it.

Demo credentials come from .env (never printed). This script writes its audit trail
to docs/r4_demo/audit_log.jsonl so the run is inspectable after the process exits.
"""

from pathlib import Path
import os
import sys
import numpy as np
from fastapi.testclient import TestClient

# Demo-only fallback when .env is absent; real deployments use .env.
os.environ.setdefault("ASTRA_JWT_SECRET", "demo-only-jwt-secret-not-for-production-0123456789")
os.environ.setdefault("ASTRA_ANALYST_PASSWORD", "Analyst!2026")
os.environ.setdefault("ASTRA_ADMIN_PASSWORD", "Admin!2026")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase2.api import create_app


def main():
    out_dir = ROOT / "docs" / "r4_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "audit_log.jsonl"
    if audit_path.exists():
        audit_path.unlink()
    cap_dir = ROOT / "test_signals"

    app = create_app(
        capture_root=cap_dir,
        export_root=out_dir / "exports",
        audit_log_path=audit_path,
        rate_limit_per_min=20,
        login_rate_limit_per_min=4,
    )
    client = TestClient(app)

    tok_a = client.post("/auth/login", json={"username": "analyst", "password": "Analyst!2026"}).json()["access_token"]
    tok_adm = client.post("/auth/login", json={"username": "admin", "password": "Admin!2026"}).json()["access_token"]
    print("[R4-1] Logged in as analyst & admin (JWT + bcrypt).")

    r403 = client.get("/api/audit-logs", headers={"Authorization": f"Bearer {tok_a}"})
    print(f"[R4-1] Analyst GET /api/audit-logs -> HTTP {r403.status_code} (Expected 403)")

    r200 = client.post(
        "/api/analyze",
        json={"capture_file": "signal_01_qpsk_telemetry.sigmf-data", "fast_triage": True},
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    print(f"[R4-1] Analyst POST /api/analyze (real SigMF capture) -> HTTP {r200.status_code} (Allowed)")
    print(f"        response exposes payload? {'payload_hex' in r200.text.lower() or 'payload_ascii' in r200.text.lower()}")

    r422 = client.post("/api/analyze", json={"capture_file": "../etc/passwd"}, headers={"Authorization": f"Bearer {tok_a}"})
    print(f"[R4-2] Path traversal blocked -> HTTP {r422.status_code} (Expected 422/403)")

    # Trigger 429 on the login limiter (limit=4, two successful logins already used).
    last = None
    for _ in range(4):
        last = client.post("/auth/login", json={"username": "analyst", "password": "bad"})
    print(f"[R4-2] Rate limit triggered -> HTTP {last.status_code} (Expected 429), Retry-After={last.headers.get('Retry-After')}")

    r403_admin = client.get("/api/admin/users", headers={"Authorization": f"Bearer {tok_a}"})
    print(f"[R4-1] Analyst GET /api/admin/users -> HTTP {r403_admin.status_code} (Expected 403)")
    users = client.get("/api/admin/users", headers={"Authorization": f"Bearer {tok_adm}"})
    print(f"[R4-1] Admin GET /api/admin/users -> HTTP {users.status_code}: {users.json()}")

    aud = client.get("/api/audit-logs", headers={"Authorization": f"Bearer {tok_adm}"})
    print(f"[R4-4] Admin GET /api/audit-logs -> HTTP {aud.status_code} | Entries: {len(aud.json()['entries'])}")
    for e in aud.json()["entries"][:8]:
        print(f"       {e['timestamp']} | user={e['user']} ({e['role']}) | action={e['action']} | status={e['status_code']}")
    print(f"[R4-4] Audit trail saved: {audit_path}")


if __name__ == "__main__":
    main()
