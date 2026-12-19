"""Tests for Phase-2 R1-R4 minimal UI screens, responsive 360px layout, and RBAC/403/429."""

from pathlib import Path
import os
import numpy as np
from PySide6.QtWidgets import QApplication

# Tests run against the real R4 API; use test-only configuration if .env is absent.
os.environ.setdefault("ASTRA_JWT_SECRET", "test-only-jwt-secret-not-for-production-0123456789")
os.environ.setdefault("ASTRA_ANALYST_PASSWORD", "Analyst!2026")
os.environ.setdefault("ASTRA_ADMIN_PASSWORD", "Admin!2026")

from astra_gui.src.app.main_window import ASTRAMainWindow
from astra_gui.src.widgets.r1_triage_tab import validate_capture_metadata


def _app():
    return QApplication.instance() or QApplication([])


def test_r1_r4_screens_and_360px_layout():
    _app()
    win = ASTRAMainWindow()
    assert "#F7F8FA" in win.styleSheet()
    assert "#FFFFFF" in win.styleSheet()
    assert win.main_stack.count() == 5

    # Resize to 360px narrow mobile width
    win.resize(360, 740)
    win.show()
    _app().processEvents()
    assert win.width() == 360
    assert win.bottom_nav.isVisible()

    # Switch across all 5 screens
    for idx in range(5):
        win.show_phase2_screen(idx)
        assert win.main_stack.currentIndex() == idx

    win.close()


def test_r1_metadata_validation_and_burst_gate(tmp_path):
    _app()
    ok, _meta, err = validate_capture_metadata(tmp_path / "missing.iq")
    assert not ok
    assert "not found" in err.lower()

    raw_iq = tmp_path / "test.iq"
    raw_iq.write_bytes(b"\x00" * 64)
    ok2, _meta2, err2 = validate_capture_metadata(raw_iq)
    assert not ok2
    assert "sample-rate metadata" in err2.lower()

    win = ASTRAMainWindow()
    noise = (0.01 * np.ones(4096, dtype=np.complex64))
    burst = (1.0 * np.ones(4096, dtype=np.complex64))
    win.r1_tab._on_chunk(noise, 192000.0, "Rec 1")
    win.r1_tab._on_chunk(burst, 192000.0, "Rec 1")
    win.r1_tab._on_chunk(noise, 192000.0, "Rec 1")
    win.r1_tab._on_chunk(noise, 192000.0, "Rec 1")
    assert win.r1_tab.queue_table.rowCount() >= 1
    win.close()


def test_r2_benchmark_loaded():
    _app()
    win = ASTRAMainWindow()
    assert win.r2_tab.mod_table.rowCount() >= 8
    assert win.r2_tab.mod_table.columnCount() == 5
    win.close()


def test_r4_rbac_403_429_and_audit():
    _app()
    win = ASTRAMainWindow()
    r4 = win.r4_tab

    # Signed out by default: protected operations are unavailable.
    assert not r4.session_active
    # The live button stays clickable so it can show the 403 sign-in gate;
    # the R1 tab itself refuses capture without an authenticated role.
    assert win.r1_tab.btn_live_cap.isEnabled()
    assert win.r1_tab._access_role == ""
    assert not win.r3_tab.btn_batch.isEnabled()

    # Wrong credentials -> 401 Unauthorized (API JWT/bcrypt), no session is created.
    r4.pass_input.setText("wrong_pass")
    assert not r4._attempt_login("admin")
    assert "401 Unauthorized" in r4.alert_banner.text()
    assert not r4.session_active

    # Analysts can sign in, but cannot view the admin audit log -> real API 403.
    r4.pass_input.setText("Analyst!2026")
    assert r4._attempt_login("analyst")
    assert r4.current_role == "analyst"
    assert "403 Forbidden" in r4.forbidden_banner.text()
    assert r4.admin_card.isHidden()
    assert not r4.audit_table.isVisible()
    assert not r4.check_permission("admin", "view_audit", "/admin/audit")
    assert "403 Forbidden" in r4.alert_banner.text()

    # Resource-level check: analyst (PROJ-A fallback) can access CAP-001, denied CAP-002.
    r4.resource_combo.setCurrentIndex(1)
    r4._test_resource_access()
    assert "permitted" in r4.alert_banner.text().lower()
    r4.resource_combo.setCurrentIndex(2)
    r4._test_resource_access()
    assert "403 Forbidden" in r4.alert_banner.text()

    # Authorized admin login -> real admin dashboard and real audit rows.
    r4._revoke_session()
    r4.pass_input.setText("Admin!2026")
    assert r4._attempt_login("admin")
    assert r4.current_role == "admin"
    assert not r4.admin_card.isHidden()
    assert not r4.audit_table.isHidden()
    assert r4.forbidden_banner.isHidden()
    assert r4.audit_table.rowCount() >= 1
    assert r4.user_table.rowCount() >= 2
    assert r4.matrix_table.columnCount() == 8  # Action + 7 roles

    # The UI's Student button is not a configured API role -> rejected, not privileged.
    r4._revoke_session()
    r4.pass_input.setText("student123")
    assert not r4._attempt_login("student")
    assert "401 Unauthorized" in r4.alert_banner.text()
    assert win.r1_tab.btn_live_cap.isEnabled()
    assert win.r1_tab._access_role == ""
    assert not win.r3_tab.btn_batch.isEnabled()

    # Trigger 429 rate limit on the real login limiter.
    r4._test_rate_limit()
    assert "429 Too Many Requests" in r4.alert_banner.text()
    win.close()
