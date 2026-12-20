"""
ASTRA End-to-End Smoke Test (UI/UX Buttons, Backend Routing, and Model Calling).
Exercises every screen, button, RBAC route, and ML/DSP model stage, and writes
structured error/warning logs to logs/smoke_test_report.json & logs/smoke_test_errors.log.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


class SmokeRunner:
    def __init__(self) -> None:
        self.results: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self.captured_warnings: List[str] = []

    def check(self, category: str, name: str, fn: Callable[[], Any]) -> Any:
        t0 = time.monotonic()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = fn()
            for w in caught:
                self.captured_warnings.append(f"[{category}::{name}] {w.category.__name__}: {w.message}")
            dt = round((time.monotonic() - t0) * 1000.0, 1)
            self.results.append({"category": category, "name": name, "status": "PASS", "ms": dt})
            print(f"  [PASS] {category:<14} | {name:<44} | {dt:7.1f} ms")
            return out
        except Exception as exc:
            dt = round((time.monotonic() - t0) * 1000.0, 1)
            tb = traceback.format_exc()
            self.results.append({"category": category, "name": name, "status": "FAIL", "ms": dt, "error": str(exc)})
            self.errors.append(f"=== FAIL: {category} :: {name} ({dt} ms) ===\n{tb}")
            print(f"  [FAIL] {category:<14} | {name:<44} | {dt:7.1f} ms -> {exc}")
            return None

    def save_logs(self) -> Dict[str, Any]:
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total": len(self.results),
            "passed": passed,
            "failed": failed,
            "warnings_count": len(self.captured_warnings),
            "results": self.results,
            "warnings": self.captured_warnings[:50],
        }
        (LOG_DIR / "smoke_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        err_lines = []
        if self.errors:
            err_lines.append("## FAILURES\n" + "\n".join(self.errors))
        if self.captured_warnings:
            err_lines.append("## WARNINGS (Model / Library)\n" + "\n".join(dict.fromkeys(self.captured_warnings)))
        (LOG_DIR / "smoke_test_errors.log").write_text("\n\n".join(err_lines) or "No errors or warnings.", encoding="utf-8")
        return report


def run_smoke_suite() -> int:
    from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea

    app = QApplication.instance() or QApplication([])
    runner = SmokeRunner()

    print("\n[ASTRA SMOKE TEST] Starting full UI/UX, Routing, and Model Calling checks...\n")

    # 1. Boot MainWindow (Login-first)
    from astra_gui.src.app.main_window import ASTRAMainWindow
    win = runner.check("UI_BOOT", "Create ASTRAMainWindow (Login-first)", lambda: ASTRAMainWindow())
    if win is None:
        runner.save_logs()
        return 1
    win.i18n.set_language("en", persist=False)
    win.show()
    app.processEvents()

    # 2. Login Screen Buttons & Validation
    def _test_login_ui():
        ls = win.login_screen
        assert win.root_stack.currentIndex() == 0
        ls.show_pass_chk.click()
        assert ls.pass_input.echoMode() == ls.pass_input.EchoMode.Normal
        ls.show_pass_chk.click()
        assert ls.pass_input.echoMode() == ls.pass_input.EchoMode.Password
        ls.user_input.setText("")
        ls.pass_input.setText("")
        ls.btn_signin.click()
        assert ls.error_banner.isVisible()
        ls.user_input.setText("admin")
        ls.pass_input.setText("wrong_pass")
        ls.btn_signin.click()
        assert "401" in ls.error_banner.text()

    runner.check("LOGIN_UI", "Show password + empty & 401 validation", _test_login_ui)

    # 3. Analyst Login + Routing + R4 403 + Sign Out
    def _test_analyst_flow():
        ls = win.login_screen
        ls.user_input.setText("analyst")
        ls.pass_input.setText("Analyst!2026")
        ls.btn_signin.click()
        app.processEvents()
        assert win.root_stack.currentIndex() == 1
        assert win.main_stack.currentIndex() == 0  # R1 Live Triage
        win._nav_buttons[3].click()  # Click R4 tab
        app.processEvents()
        assert win.r4_tab.admin_card.isHidden()
        assert win.r4_tab.mat_card.isHidden()
        assert win.r4_tab.audit_table.isHidden()
        win.r4_tab.resource_combo.setCurrentIndex(1)
        win.r4_tab._test_resource_access()
        assert "permitted" in win.r4_tab.alert_banner.text().lower()
        win.r4_tab.resource_combo.setCurrentIndex(2)
        win.r4_tab._test_resource_access()
        assert "403" in win.r4_tab.alert_banner.text()
        win.signout_btn.click()
        app.processEvents()
        assert win.root_stack.currentIndex() == 0

    runner.check("RBAC_ANALYST", "Analyst login -> R1, R4 hidden/403, Sign Out", _test_analyst_flow)

    # 4. Admin Login + Routing + User/Audit/429
    def _test_admin_flow():
        ls = win.login_screen
        ls.user_input.setText("admin")
        ls.pass_input.setText("Admin!2026")
        ls.btn_signin.click()
        app.processEvents()
        assert win.root_stack.currentIndex() == 1
        assert win.main_stack.currentIndex() == 3  # R4 Admin
        assert not win.r4_tab.admin_card.isHidden()
        assert not win.r4_tab.mat_card.isHidden()
        assert not win.r4_tab.audit_table.isHidden()
        assert win.r4_tab.matrix_table.columnCount() == 3
        win.r4_tab.btn_429.click()
        assert "429" in win.r4_tab.alert_banner.text()

    runner.check("RBAC_ADMIN", "Admin login -> R4 Overview/Matrix/Audit + 429", _test_admin_flow)

    # 5. Header Navigation, i18n, Onboarding Tour, and 360px Mobile Check
    def _test_nav_i18n_360():
        for idx, btn in enumerate(win._nav_buttons):
            btn.click()
            app.processEvents()
            assert win.main_stack.currentIndex() == idx
        for code in ("te", "hi", "en"):
            win._lang_buttons[code].click()
            app.processEvents()
            assert win.i18n.language == code
        win.tour_btn.click()
        app.processEvents()
        assert win._onboarding_dialog is not None
        win._onboarding_dialog.next_btn.click()
        win._onboarding_dialog.skip_btn.click()

        win.resize(360, 740)
        app.processEvents()
        assert win.bottom_nav.isVisible()
        for tab in (win.login_screen, win.r1_tab, win.r2_tab, win.r3_tab, win.r4_tab):
            for sc in tab.findChildren(QScrollArea):
                assert sc.horizontalScrollBar().maximum() == 0
        win.resize(1280, 800)
        app.processEvents()

    runner.check("UX_RESPONSIVE", "Nav buttons, EN/TE/HI i18n, Tour, 360px", _test_nav_i18n_360)

    # 6. R1, R2, R3 Button & Plot Smoke Tests
    def _test_r1_r2_r3_buttons():
        win._nav_buttons[0].click()
        noise = 0.01 * np.ones(4096, dtype=np.complex64)
        burst = 1.0 * np.ones(4096, dtype=np.complex64)
        win.r1_tab._on_chunk(noise, 192000.0, "Rec 1")
        win.r1_tab._on_chunk(burst, 192000.0, "Rec 1")
        win.r1_tab._on_chunk(noise, 192000.0, "Rec 1")
        win.r1_tab._on_chunk(noise, 192000.0, "Rec 1")
        assert win.r1_tab.queue_table.rowCount() >= 1
        win.r1_tab.btn_pause.click()
        win.r1_tab.btn_reset.click()

        win._nav_buttons[1].click()
        win.r2_tab.btn_reload.click()
        assert win.r2_tab.mod_table.rowCount() >= 8

        win._nav_buttons[2].click()
        assert win.r3_tab.psd_curve is not None
        assert win.r3_tab.const_scatter is not None
        assert win.r3_tab.wf_img is not None

    runner.check("R1_R2_R3_UI", "R1 burst gate, R2 reload, R3 5 plots", _test_r1_r2_r3_buttons)

    # 7. Workstation Buttons (Navigator, Timeline, Dock, 3D Camera)
    def _test_workstation_buttons():
        win._nav_buttons[4].click()
        app.processEvents()
        win.navigator.items_map[7].clicked.emit(7)
        win.timeline.btn_next.click()
        win.timeline.btn_prev.click()
        win.timeline.btn_replay.click()
        win.scientific_dock.btn_fullscreen.click()
        win.scientific_dock.btn_fullscreen.click()
        win.signal_world.camera.set_top_view()
        win.signal_world.camera.set_front_view()
        win.signal_world.camera.set_tunnel_view()
        win.signal_world.camera.reset_view()

    runner.check("WORKSTATION", "Navigator, Timeline, Dock fullscreen, 3D cam", _test_workstation_buttons)

    # 8. Backend Model Calling & Pipeline Routing
    def _test_backend_models():
        from astra_cli.analyze import load_iq_file, run_full_pipeline

        wav_path = ROOT / "full_verification_suite" / "bpsk_snr20db_v3.wav"
        iq, fs = load_iq_file(wav_path)
        res = run_full_pipeline(iq_data=iq[:16384], sample_rate=float(fs), source_name="smoke_bpsk", top_k=3, device="auto", fast_triage=True)
        mod = res.get("stages", {}).get("modulation", {}).get("predicted_class")
        assert mod and mod != "ERROR", f"Unexpected model output: {res}"

    runner.check("MODEL_CALL", "load_iq_file + run_full_pipeline(fast_triage)", _test_backend_models)

    win.close()
    report = runner.save_logs()
    print(f"\n[SMOKE SUMMARY] Passed: {report['passed']}/{report['total']} | Failed: {report['failed']} | Warnings: {report['warnings_count']}")
    print(f"Logs written to: {LOG_DIR / 'smoke_test_report.json'} and {LOG_DIR / 'smoke_test_errors.log'}")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_smoke_suite())
