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

    # Resize to 360px narrow mobile width after entering app shell
    win.root_stack.setCurrentIndex(1)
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
    win.i18n.set_language("en", persist=False)
    r4 = win.r4_tab

    # Starts on Login-first screen (signed out)
    assert win.root_stack.currentIndex() == 0
    assert not r4.session_active
    assert win.r1_tab._access_role == ""
    assert not win.r3_tab.btn_batch.isEnabled()

    # Show Password toggle works
    assert win.login_screen.pass_input.echoMode() == win.login_screen.pass_input.EchoMode.Password
    win.login_screen.show_pass_chk.setChecked(True)
    assert win.login_screen.pass_input.echoMode() == win.login_screen.pass_input.EchoMode.Normal

    # Wrong credentials -> 401 Unauthorized on login screen, stays on login screen
    win.login_screen.user_input.setText("admin")
    win.login_screen.pass_input.setText("wrong_pass")
    win.login_screen._on_submit()
    assert "401 Unauthorized" in win.login_screen.error_banner.text()
    assert win.root_stack.currentIndex() == 0
    assert not r4.session_active

    # Analyst login -> routes directly to R1 Live Triage, R4 shows 403 for admin sections
    win.login_screen.user_input.setText("analyst")
    win.login_screen.pass_input.setText("Analyst!2026")
    win.login_screen._on_submit()
    assert win.root_stack.currentIndex() == 1
    assert win.main_stack.currentIndex() == 0  # R1 Live Triage
    assert r4.current_role == "analyst"
    assert r4.admin_card.isHidden()
    assert r4.mat_card.isHidden()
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

    # Sign Out -> clears session and returns to Login Screen
    win._on_sign_out()
    assert win.root_stack.currentIndex() == 0
    assert not r4.session_active

    # Authorized admin login -> routes directly to Admin R4 Overview/Audit, 2-role matrix
    win.login_screen.user_input.setText("admin")
    win.login_screen.pass_input.setText("Admin!2026")
    win.login_screen._on_submit()
    assert win.root_stack.currentIndex() == 1
    assert win.main_stack.currentIndex() == 3  # R4 Admin
    assert r4.current_role == "admin"
    assert not r4.admin_card.isHidden()
    assert not r4.mat_card.isHidden()
    assert not r4.audit_table.isHidden()
    assert r4.forbidden_banner.isHidden()
    assert r4.audit_table.rowCount() >= 1
    assert r4.user_table.rowCount() >= 2
    assert r4.matrix_table.columnCount() == 3  # Action + Analyst + Admin

    # Trigger 429 rate limit on the real login limiter.
    r4._test_rate_limit()
    assert "429 Too Many Requests" in r4.alert_banner.text()
    win.close()
