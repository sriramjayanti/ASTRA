"""R5: multilingual, voice/alert, 360px layout and onboarding tests."""
import os

import numpy as np
from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea

from astra_gui.src.core.r5_state import R5State


def _app():
    return QApplication.instance() or QApplication([])


def _clear_r5_settings():
    for key in ("onboarding_done", "voice_enabled", "language"):
        R5State.remove(key)
    try:
        from astra_gui.src.core.i18n import I18nManager

        I18nManager.instance().set_language("en", persist=False)
    except Exception:
        pass


def test_language_switch_and_accessibility_names():
    _app()
    from astra_gui.src.app.main_window import ASTRAMainWindow

    win = ASTRAMainWindow()
    win._on_language_clicked("te")
    assert "లైవ్" in win._nav_buttons[0].text()
    assert win.i18n.language == "te"
    assert win.tour_btn.accessibleName()
    for btn in win.findChildren(QPushButton):
        assert btn.accessibleName() or btn.text(), "button lacks accessible name/text"
    win._on_language_clicked("hi")
    assert "लाइव" in win._nav_buttons[0].text()
    win._on_language_clicked("en")
    assert win._nav_buttons[0].text() == "R1 Live Triage"
    win.close()
    _clear_r5_settings()


def test_onboarding_has_exactly_five_replayable_steps():
    _app()
    from astra_gui.src.app.main_window import ASTRAMainWindow

    win = ASTRAMainWindow()
    win._on_language_clicked("te")
    win.open_onboarding()
    dlg = win._onboarding_dialog
    assert dlg is not None
    assert dlg.TOTAL_STEPS == 5
    titles = []
    for step in range(5):
        dlg._step = step
        dlg._refresh()
        titles.append(dlg.title_lbl.text())
        assert dlg.step_lbl.text().startswith("దశ")
    assert len(set(titles)) == 5
    dlg._step = 4
    dlg._refresh()
    assert dlg.next_btn.text() == "ముగించు"
    dlg._finish()
    assert str(R5State.get("onboarding_done")) == "true"
    win._on_language_clicked("en")
    # Replay must work even after the first-run flag is set.
    win.open_onboarding()
    assert win._onboarding_dialog is not None
    win._onboarding_dialog.close()
    win.close()
    _clear_r5_settings()


def test_360px_screens_have_zero_horizontal_scroll_and_card_tables():
    _app()
    from astra_gui.src.app.main_window import ASTRAMainWindow

    win = ASTRAMainWindow()
    win.root_stack.setCurrentIndex(1)
    win.resize(360, 740)
    win.show()
    _app().processEvents()
    assert win.width() == 360
    assert win.bottom_nav.isVisible()
    assert win.header_bar.width() <= 360
    for tab in (win.r1_tab, win.r2_tab, win.r3_tab, win.r4_tab):
        win.show_phase2_screen((win.r1_tab, win.r2_tab, win.r3_tab, win.r4_tab).index(tab))
        _app().processEvents()
        for scroll in tab.findChildren(QScrollArea):
            assert scroll.horizontalScrollBar().maximum() == 0
    # At least one wide table has been replaced by stacked key-value cards.
    assert any(mt.label.isVisible() for mt in win._mobile_tables)
    win.close()


def test_r1_burst_draws_r3_graphs_when_signed_out_without_exposing_payload():
    _app()
    from astra_gui.src.app.main_window import ASTRAMainWindow

    win = ASTRAMainWindow()
    rng = np.random.default_rng(1)
    samples = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex64)
    burst = {
        "burst_id": "B001", "source": "you_captured_correctly.wav", "samples": samples,
        "sample_rate": 192000.0, "modulation": "QPSK", "symbol_rate": 9600.0,
        "cfo_hz": 0.0, "snr_db": 15.0, "evm_percent": 5.0, "confidence": 0.8,
        "payload_text": "SECRET", "payload_hex": "534543524554", "crc_passed": True,
        "crc_status": "CRC_PASS", "frame_regions": [{"type": "PAYLOAD", "start": 0, "end": 48}],
        "top_candidates": [], "pipeline_result": {"final": {"modulation": "QPSK"}},
    }
    win.r3_tab.load_burst_result(burst)
    _app().processEvents()
    # Graphs/parameters are visible even before R4 sign-in ...
    assert win.r3_tab._active_data.get("samples") is not None
    assert len(win.r3_tab.time_curve_i.getData()[0]) > 0
    # ... but recovered payload/report data stays protected.
    assert win.r3_tab._active_data.get("payload_hex") == ""
    assert win.r3_tab._active_data.get("pipeline_result") is None
    assert not win.r3_tab.btn_export_html.isEnabled()
    win.close()
    _clear_r5_settings()


def test_non_reading_alert_banner():
    _app()
    from astra_gui.src.app.main_window import ASTRAMainWindow

    win = ASTRAMainWindow()
    win.root_stack.setCurrentIndex(1)
    win.show()
    _app().processEvents()
    win._on_language_clicked("te")
    win.r1_tab.alert_event.emit("pass", "burst")
    _app().processEvents()
    assert win.alert_banner.isVisible()
    assert win.alert_banner.text().startswith("✓")
    win.close()
    _clear_r5_settings()


def test_r4_password_show_hide_toggles():
    _app()
    from PySide6.QtWidgets import QLineEdit
    from astra_gui.src.app.main_window import ASTRAMainWindow

    win = ASTRAMainWindow()
    login = win.login_screen
    assert login.pass_input.echoMode() == QLineEdit.Password
    login.show_pass_chk.setChecked(True)
    assert login.pass_input.echoMode() == QLineEdit.Normal
    login.show_pass_chk.setChecked(False)
    assert login.pass_input.echoMode() == QLineEdit.Password

    r4 = win.r4_tab
    edit, btn = r4.new_pass_edit, r4.new_pass_toggle_btn
    assert edit.echoMode() == QLineEdit.Password
    assert btn.text() == "Show"
    btn.click()
    assert edit.echoMode() == QLineEdit.Normal
    assert btn.text() == "Hide"
    btn.click()
    assert edit.echoMode() == QLineEdit.Password
    assert btn.text() == "Show"
    win.close()
    _clear_r5_settings()


def test_r1_queue_click_shows_done_and_waiting_bursts():
    _app()
    from astra_gui.src.app.main_window import ASTRAMainWindow

    win = ASTRAMainWindow()
    r1 = win.r1_tab
    r1.reset_replay()
    r1._burst_rows = [
        {"burst_id": "B001", "source": "Rec 1", "modulation": "BPSK", "symbol_rate": 15282.0, "cfo_hz": -6604.4, "snr_db": 7.4, "confidence": 0.72, "latency_s": 1.83, "status": "Done"},
        {"burst_id": "B002", "source": "Rec 2", "modulation": "QPSK", "symbol_rate": 24000.0, "cfo_hz": 120.0, "snr_db": 18.5, "confidence": 0.94, "latency_s": 1.42, "status": "Done"},
        {"burst_id": "B003", "source": "Rec 3"},
    ]
    r1.queue_table.setRowCount(3)

    # Click Done row B001
    r1._on_queue_row_clicked(0, 0)
    assert r1._kv_vals["Burst ID"].text() == "B001"
    assert r1._kv_vals["Modulation"].text() == "BPSK"

    # Click Done row B002
    r1._on_queue_row_clicked(1, 0)
    assert r1._kv_vals["Burst ID"].text() == "B002"
    assert r1._kv_vals["Modulation"].text() == "QPSK"

    # Click Waiting row B003 -> updates panel to B003 / Queued... instead of staying stuck on B002
    r1._on_queue_row_clicked(2, 0)
    assert r1._kv_vals["Burst ID"].text() == "B003"
    assert r1._kv_vals["Modulation"].text() == "Queued..."

    # New burst B004 triaged in background should NOT overwrite pinned B003
    r1._burst_rows.append({"burst_id": "B004", "source": "Rec 1"})
    r1.queue_table.setRowCount(4)
    r1._on_burst_triaged({"burst_id": "B004", "source": "Rec 1", "modulation": "8PSK", "symbol_rate": 12000.0, "cfo_hz": 0.0, "snr_db": 20.0, "confidence": 0.9, "latency_s": 1.1, "status": "Done"})
    assert r1._kv_vals["Burst ID"].text() == "B003"

    # When pinned B003 finishes, panel updates to B003's real metrics
    r1._on_burst_triaged({"burst_id": "B003", "source": "Rec 3", "modulation": "2-FSK", "symbol_rate": 9600.0, "cfo_hz": 50.0, "snr_db": 15.0, "confidence": 0.88, "latency_s": 1.2, "status": "Done"})
    assert r1._kv_vals["Burst ID"].text() == "B003"
    assert r1._kv_vals["Modulation"].text() == "2-FSK"

    win.close()
    _clear_r5_settings()


def test_r1_stop_button_and_100_burst_limit_notification():
    _app()
    import numpy as np
    from astra_gui.src.app.main_window import ASTRAMainWindow
    from astra_gui.src.widgets.r1_triage_tab import MAX_CONTINUOUS_BURSTS

    win = ASTRAMainWindow()
    r1 = win.r1_tab
    assert r1.btn_stop.text() == "Stop"

    r1.reset_replay()
    r1._burst_counter = MAX_CONTINUOUS_BURSTS - 1
    r1._noise_floor = 1e-4
    r1._in_burst = True
    r1._burst_src = "Rec 1"
    r1._burst_fs = 192000.0
    r1._burst_buf = [np.ones(4096, dtype=np.complex64)]
    r1._finalize_burst()

    assert r1._burst_counter == MAX_CONTINUOUS_BURSTS
    assert "100/100" in r1.stream_badge.text()
    assert not r1.err_banner.isHidden()
    assert "100-burst" in r1.err_banner.text()

    win.close()
    _clear_r5_settings()


def test_r3_estimated_unverified_structure_from_transformer_regions():
    _app()
    from astra_gui.src.app.main_window import ASTRAMainWindow

    win = ASTRAMainWindow()
    r3 = win.r3_tab
    sample_burst = {
        "burst_id": "OTA_EST_01",
        "modulation": "QPSK",
        "symbol_rate": 9600.0,
        "crc_passed": False,
        "crc_valid": False,
        "frame_regions": [
            {"type": "SYNC", "start": 0, "end": 16, "confidence": 0.91},
            {"type": "HEADER", "start": 16, "end": 48, "confidence": 0.78},
            {"type": "PAYLOAD", "start": 48, "end": 176, "confidence": 0.85},
            {"type": "CRC", "start": 176, "end": 192, "confidence": 0.64},
        ],
    }

    # Signed-out view must hide estimated segments too
    r3.set_access("")
    r3.load_burst_result(sample_burst)
    assert r3._seg_labels["SYNC"].text() == "—"
    assert "Pass" not in r3.crc_badge.text()

    # Signed-in analyst sees honest Estimated (Unverified) labels (never CRC Pass)
    r3.set_access("analyst")
    r3.load_burst_result(sample_burst)
    assert r3.crc_badge.text() == "Estimated (Unverified)"
    assert r3._seg_labels["SYNC"].text().startswith("Est. 0–16")
    assert r3._seg_labels["HEADER / LEN"].text().startswith("Est. 16–48")
    assert r3._seg_labels["PAYLOAD"].text().startswith("Est. 48–176")
    assert "unverified" in r3._seg_labels["CRC-16"].text().lower()

    win.close()
    _clear_r5_settings()
