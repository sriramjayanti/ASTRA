"""
R4 Live Demo Script (MC-3):
  1. Logs in as 'analyst' and 'admin'
  2. Proves 'analyst' gets 403 on admin-only endpoints
  3. Triggers 429 rate limit
  4. Prints Admin Audit Log entries
"""

from pathlib import Path
import os
import sys
import tempfile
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
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cap_dir = tmp / "captures"
        cap_dir.mkdir()
        np.save(cap_dir / "demo.npy", np.ones(2048, dtype=np.complex64))

        app = create_app(
            capture_root=cap_dir,
            export_root=tmp / "exports",
            audit_log_path=tmp / "audit.jsonl",
            rate_limit_per_min=5,
            login_rate_limit_per_min=4,
        )
        client = TestClient(app)

        tok_a = client.post("/auth/login", json={"username": "analyst", "password": "Analyst!2026"}).json()["access_token"]
        tok_adm = client.post("/auth/login", json={"username": "admin", "password": "Admin!2026"}).json()["access_token"]
        print("[R4-1] Logged in as analyst & admin (JWT + bcrypt).")

        r403 = client.get("/api/audit-logs", headers={"Authorization": f"Bearer {tok_a}"})
        print(f"[R4-1] Analyst GET /api/audit-logs -> HTTP {r403.status_code} (Expected 403)")

        r200 = client.post("/api/analyze", json={"capture_file": "demo.npy", "fast_triage": True}, headers={"Authorization": f"Bearer {tok_a}"})
        print(f"[R4-1] Analyst POST /api/analyze   -> HTTP {r200.status_code} (Allowed)")

        r422 = client.post("/api/analyze", json={"capture_file": "../etc/passwd"}, headers={"Authorization": f"Bearer {tok_a}"})
        print(f"[R4-2] Path traversal blocked      -> HTTP {r422.status_code} (Expected 422)")

        # Trigger 429 on /auth/login (limit=4, 2 already used above)
        for _ in range(3):
            resp = client.post("/auth/login", json={"username": "analyst", "password": "bad"})
        print(f"[R4-2] Rate limit triggered        -> HTTP {resp.status_code} (Expected 429)")

        aud = client.get("/api/audit-logs", headers={"Authorization": f"Bearer {tok_adm}"})
        print(f"[R4-4] Admin GET /api/audit-logs   -> HTTP {aud.status_code} | Entries: {len(aud.json()['entries'])}")
        for e in aud.json()["entries"][:5]:
            print(f"       {e['timestamp']} | user={e['user']} ({e['role']}) | action={e['action']} | status={e['status_code']}")


if __name__ == "__main__":
    main()
