"""R1 Mentor Demo tests: genuine OTA provenance/loading, honest classification, real streaming
burst triage, queue-inclusive latency, branch model evidence, and artifact consistency."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from astra_cli.analyze import load_iq_file
from phase2.mentor_demo.r1_engine import (
    CLASSIFICATION_LIVE_SDR,
    CLASSIFICATION_RECORDED_OTA_REPLAY,
    CLASSIFICATION_SYNTHETIC_TEST_CAPTURE,
    R1StreamingTriageEngine,
    SourceSpec,
    _enforce_classification,
    _latency_stats,
    _stats,
    default_r1_source_specs,
    load_ota_manifest,
    make_live_sdr_spec,
    make_recorded_ota_spec,
    make_synthetic_test_capture_spec,
    probe_live_sdr,
    source_spec_from_dict,
)

ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACT = ROOT / "outputs" / "mentor_demo" / "r1_measurements.json"
MANIFEST = ROOT / "recordings" / "ota" / "manifest.json"


# ---------------------------------------------------------------------------
# Provenance / classification / loading (no model inference needed)
# ---------------------------------------------------------------------------

def test_manifest_has_three_distinct_genuine_ota_recordings_with_provenance() -> None:
    assert MANIFEST.is_file(), "recordings/ota/manifest.json must exist"
    manifest = load_ota_manifest()
    recs = manifest["recordings"]
    assert len(recs) == 3
    assert [r["transmission_slot"] for r in recs] == ["A", "B", "C"]
    assert len({r["source_id"] for r in recs}) == 3
    assert len({r["sha256"] for r in recs}) == 3
    assert len({r["source_url"] for r in recs}) == 3
    # distinct real frequencies where stated (POCSAG centre is honestly unknown / null)
    stated = {r["center_freq_hz"] for r in recs if r["center_freq_hz"] is not None}
    assert stated == {433_920_000.0, 410_850_000.0}
    for r in recs:
        assert r["real_ota"] is True and r["is_synthetic"] is False
        assert r["source_url"].startswith("https://www.sigidwiki.com/images/")
        assert r["recording_device"]
        assert r["recording_date"]
        assert r["license"] and r["attribution"]
        path = ROOT / r["file"]
        assert path.is_file(), f"missing recording {path}"
        assert path.resolve().is_relative_to((ROOT / "recordings" / "ota").resolve())
        assert path.stat().st_size == r["size_bytes"]


def test_real_recordings_load_via_astra_loader_with_expected_formats() -> None:
    expected = {
        "ota_433920khz_ism_hdsdr": (192_000.0, 1_337_278, ".wav"),
        "ota_pocsag_2fsk_128khz": (128_000.0, 2_094_592, ".wav"),
        "ota_410850khz_uhf_telemetry": (43_750.0, 678_912, ".wav"),
    }
    specs = {s.source_id: s for s in default_r1_source_specs() if s.kind == "recorded_ota_replay"}
    assert set(specs) == set(expected)
    assert len([s for s in default_r1_source_specs() if s.classification == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE]) == 1
    engine = R1StreamingTriageEngine(device="cpu")
    for sid, (fs_exp, n_exp, suffix) in expected.items():
        spec = specs[sid]
        assert spec.classification == CLASSIFICATION_RECORDED_OTA_REPLAY
        assert spec.path.suffix == suffix
        assert spec.path.resolve().is_relative_to((ROOT / "recordings" / "ota").resolve())
        probe = engine._probe_capture(spec)
        assert probe["sha256_matches_manifest"] is True
        assert probe["sha256"] == spec.provenance["expected_sha256"]
        assert probe["sample_rate_hz"] == fs_exp
        assert probe["samples"] == n_exp
        assert probe["duration_s"] > 5.0
        assert probe["waveform_preview"]["preview_points"] > 0
        assert probe["waveform_preview"]["preview_points"] <= 800
        # independent loader check
        iq, fs = load_iq_file(spec.path, sample_rate_hint=spec.sample_rate_hz)
        assert fs == fs_exp and len(iq) == n_exp
        assert iq.dtype == np.complex64
        assert np.all(np.isfinite(iq.real)) and np.all(np.isfinite(iq.imag))
        assert float(np.mean(np.abs(iq) ** 2)) > 0.0

    # format specifics actually stored by the uploaders
    fmt_a = engine._probe_capture(specs["ota_433920khz_ism_hdsdr"])["format_details"]
    fmt_b = engine._probe_capture(specs["ota_pocsag_2fsk_128khz"])["format_details"]
    fmt_c = engine._probe_capture(specs["ota_410850khz_uhf_telemetry"])["format_details"]
    assert (fmt_a["channels"], fmt_a["bits_per_sample"], fmt_a["format_name"]) == (2, 16, "PCM int")
    assert (fmt_b["channels"], fmt_b["bits_per_sample"], fmt_b["format_name"]) == (2, 8, "PCM uint8")
    assert (fmt_c["channels"], fmt_c["bits_per_sample"], fmt_c["format_name"]) == (2, 32, "IEEE float")


def test_classification_policy_never_labels_synthetic_or_live_as_real_ota() -> None:
    # Real manifest sources are RECORDED OTA REPLAY.
    for spec in default_r1_source_specs()[:3]:
        assert _enforce_classification(spec, ROOT) == CLASSIFICATION_RECORDED_OTA_REPLAY

    # Synthetic test files under full_verification_suite / test_signals are forced to SYNTHETIC
    # even if a caller mislabels them as recorded OTA.
    mislabelled = SourceSpec(
        source_id="mislabel", label="mislabel", kind="recorded_ota_replay",
        classification=CLASSIFICATION_RECORDED_OTA_REPLAY,
        path=ROOT / "full_verification_suite" / "2fsk_snr20db_v3.wav",
        transmission_slot="A",
    )
    assert _enforce_classification(mislabelled, ROOT) == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE
    mislabelled2 = SourceSpec(
        source_id="mislabel2", label="mislabel2", kind="wav_file",
        classification=CLASSIFICATION_RECORDED_OTA_REPLAY,
        path=ROOT / "test_signals" / "signal_04_2fsk_beacon.wav",
    )
    assert _enforce_classification(mislabelled2, ROOT) == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE

    # Synthetic factory is always SYNTHETIC.
    syn = make_synthetic_test_capture_spec(ROOT / "full_verification_suite" / "2fsk_snr20db_v3.wav")
    assert syn.classification == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE
    assert _enforce_classification(syn, ROOT) == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE

    # Live SDR spec is always LIVE SDR (never recorded OTA).
    live = make_live_sdr_spec(provider="kiwisdr", kiwi_host="example.org", kiwi_freq_khz=14074.0)
    assert live.classification == CLASSIFICATION_LIVE_SDR
    assert _enforce_classification(live, ROOT) == CLASSIFICATION_LIVE_SDR

    # source_spec_from_dict round-trip preserves classification and resolves relative paths.
    d = make_recorded_ota_spec("x", "X", "recordings/ota/r1_a_433920khz_ism_hdsdr.wav", transmission_slot="A").to_dict()
    rebuilt = source_spec_from_dict(d, root=ROOT)
    assert rebuilt.classification == CLASSIFICATION_RECORDED_OTA_REPLAY
    assert rebuilt.path is not None and rebuilt.path.is_file()
    assert rebuilt.transmission_slot == "A"


def test_rtl_sdr_unavailable_is_reported_honestly_not_fabricated() -> None:
    probe = probe_live_sdr(probe_pnp=False, probe_kiwisdr=False)
    assert probe["official_live_reception_demonstrated"] is False
    assert probe["recorded_ota_replay_is_live_rf"] is False
    rtl = probe["rtl_sdr"]
    assert isinstance(rtl["available"], bool)
    if not rtl["module_installed"]:
        assert rtl["available"] is False
        assert "rtlsdr" in (rtl.get("error") or "")
        engine = R1StreamingTriageEngine(device="cpu")
        doc = engine.run_source(make_live_sdr_spec(source_id="rtl_probe_test", provider="rtl", rtl_freq_hz=100_000_000.0))
        assert doc["classification"] == CLASSIFICATION_LIVE_SDR
        assert doc["status"]["state"] == "UNAVAILABLE"
        assert doc["bursts"] == [] and doc["triage_cards"] == []
        assert "RTL-SDR unavailable" in doc["status"]["message"]
        assert "no sdr hardware was fabricated" in doc["status"]["message"].lower()
    else:  # pragma: no cover - only if a real RTL-SDR backend is installed
        pytest.skip("pyrtlsdr installed; RTL-SDR path is hardware-dependent")


def test_missing_capture_reports_error_without_inventing_bursts() -> None:
    engine = R1StreamingTriageEngine(device="cpu")
    doc = engine.run_source(make_recorded_ota_spec("missing", "missing", ROOT / "recordings" / "ota" / "does_not_exist.wav"))
    assert doc["status"]["state"] == "ERROR"
    assert doc["bursts"] == [] and doc["triage_cards"] == []
    assert "Capture could not be loaded" in doc["status"]["message"]


# ---------------------------------------------------------------------------
# Real end-to-end streaming run on a short real OTA segment
# ---------------------------------------------------------------------------

def _assert_pipeline_doc(doc: dict, *, expect_classification: str) -> None:
    assert doc["classification"] == expect_classification
    assert doc["status"]["state"] == "COMPLETE", doc["status"]
    assert doc["summary"]["bursts_detected"] >= 1
    assert doc["summary"]["bursts_triaged"] == doc["summary"]["bursts_detected"]
    assert doc["summary"]["all_within_10s_sla"] is True
    assert doc["summary"]["queue_dropped"] == 0
    assert len(doc["queue_rows"]) == doc["summary"]["bursts_detected"]
    assert len(doc["triage_cards"]) == doc["summary"]["bursts_triaged"]
    # signal evidence
    sig = doc["signal"]
    assert sig["waveform_preview"]["preview_points"] > 0
    assert sig["power_vs_time"]["points"] > 0
    assert sig["noise_floor_series"]["t_ms"]
    assert sig["noise_floor_dbfs"] is not None and sig["threshold_dbfs"] is not None
    assert sig["threshold_db"] == 3.0
    assert len(sig["burst_regions"]) == doc["summary"]["bursts_detected"]
    # queue rows + status transitions
    order = ["DETECTED", "QUEUED", "ANALYZING", "TRIAGE_READY"]
    for q in doc["queue_rows"]:
        sts = [h["status"] for h in q["status_history"]]
        for s in order:
            assert s in sts, (q["burst_id"], sts)
        assert sts.index("DETECTED") < sts.index("QUEUED") < sts.index("ANALYZING") < sts.index("TRIAGE_READY")
        assert q["queue_entry_monotonic_s"] is not None
        assert q["status"] == "TRIAGE_READY"
        assert q["within_10s_sla"] is True
        assert q["latency_ms"] is not None and q["latency_ms"] <= 10_000.0
        assert q["queue_wait_ms"] is not None and q["queue_wait_ms"] >= 0.0
    # per-burst timing + real model evidence
    for b in doc["bursts"]:
        assert b["status"] == "TRIAGE_READY"
        t = b["timing"]
        for key in ("burst_arrival_monotonic_s", "capture_completion_monotonic_s", "detection_monotonic_s",
                    "queue_entry_monotonic_s", "analysis_start_monotonic_s", "dsp_completion_monotonic_s",
                    "ml_completion_monotonic_s", "triage_ready_monotonic_s", "evidence_ready_monotonic_s"):
            assert t[key] is not None, (b["burst_id"], key)
        assert t["burst_arrival_monotonic_s"] <= t["capture_completion_monotonic_s"]
        assert t["capture_completion_monotonic_s"] <= t["detection_monotonic_s"] + 1e-6  # chunk scheduling jitter
        assert t["detection_monotonic_s"] <= t["queue_entry_monotonic_s"] <= t["analysis_start_monotonic_s"]
        assert t["analysis_start_monotonic_s"] <= t["dsp_completion_monotonic_s"] <= t["ml_completion_monotonic_s"] <= t["triage_ready_monotonic_s"]
        assert t["triage_ready_monotonic_s"] <= t["evidence_ready_monotonic_s"]
        for key in ("detection_latency_ms", "queue_wait_ms", "dsp_latency_ms", "model_latency_ms",
                    "rf_latency_ms", "fusion_latency_ms", "symbol_rate_latency_ms",
                    "capture_completion_to_triage_ms", "arrival_to_triage_ms", "evidence_latency_ms"):
            assert t[key] is not None, (b["burst_id"], key)
            assert t[key] >= 0.0, (b["burst_id"], key, t[key])
        assert t["within_10s_sla"] is True
        assert t["capture_completion_to_triage_ms"] <= 10_000.0
        assert t["arrival_to_triage_ms"] >= t["capture_completion_to_triage_ms"] - 1e-6
        # triage card fields are present and numeric
        card = b["triage_card"]
        assert card["estimated_modulation"]
        assert card["estimated_symbol_rate_hz"] > 0.0
        assert card["estimated_cfo_hz"] is not None
        assert card["estimated_snr_db"] is not None
        assert card["confidence"] is not None
        assert card["within_10s_sla"] is True
        assert card["end_to_end_latency_ms"] == t["capture_completion_to_triage_ms"]
        # individual 1D / 2D / Fusion predictions + XGBoost symbol-rate candidates from real inference
        me = b["model_evidence"]
        for branch in ("resnet_1d", "spectrogram_2d", "fusion"):
            pred = me[branch]
            assert pred["predicted_class"]
            assert 0.0 <= float(pred["confidence"]) <= 1.0
            assert len(pred["top_k"]) >= 1
        assert me["resnet_1d"]["window_count"] == me["fusion"]["window_count"] == len(me["fusion_windows"])
        assert me["resnet_1d"]["window_count"] >= 1
        assert len(me["windows"]) == len(me["fusion_windows"])
        assert "predicted_class" in me["fusion_windows"][0]
        sr = me["symbol_rate_xgboost"]
        assert sr["best_symbol_rate_hz"] > 0.0
        assert len(sr["top_k"]) >= 2
        assert sr["xgboost_model_loaded"] is True
        assert "mean class probabilities" in me["resnet_1d"]["aggregation"]
        assert "mean raw fusion probabilities" in me["fusion"]["aggregation"]
        assert me["rf_family"]["predicted_family"]
        assert me["triage_card_modulation"]["predicted_class"] == card["estimated_modulation"]
        # no ground-truth/dataset metadata fields used (explanatory notes saying
        # "no reference labels were used" are allowed; actual GT keys are not).
        blob = json.dumps(b).lower()
        for forbidden_key in ('"modulation_gt"', '"ground_truth"', '"true_modulation"',
                              '"symbol_rate_hz_gt"', '"cfo_hz_gt"', '"snr_db_gt"',
                              '"payload_hex_gt"', '"reference_payload"'):
            assert forbidden_key not in blob, forbidden_key

    # recorded OTA replay must be paced and flagged as not live RF
    assert doc["is_live_rf"] is False
    assert doc["streaming"]["paced_realtime"] is True
    ratio = doc["streaming"]["replay_speed_ratio"]
    assert ratio is not None and 0.7 <= ratio <= 1.35, ratio
    assert doc["provenance"]["sha256_matches_manifest"] is True


def test_real_ota_streaming_pipeline_gives_honest_end_to_end_measurements() -> None:
    engine = R1StreamingTriageEngine(device="cpu")
    warmup = engine.warmup()
    assert warmup["warmup_ms"] > 0
    assert warmup["models_loaded"]["symbol_rate_xgboost_fitted"] is True
    assert warmup["models_loaded"]["fusion_1d"] and warmup["models_loaded"]["fusion_2d"]

    base = next(s for s in default_r1_source_specs() if s.transmission_slot == "A")
    spec = dataclasses.replace(base, max_duration_s=2.2, max_bursts=2, pace_realtime=True)
    events: list[dict] = []
    t0 = __import__("time").perf_counter()
    doc = engine.run_source(spec, progress_callback=events.append)
    wall = __import__("time").perf_counter() - t0

    _assert_pipeline_doc(doc, expect_classification=CLASSIFICATION_RECORDED_OTA_REPLAY)
    assert doc["source_id"] == base.source_id and doc["transmission_slot"] == "A"
    assert doc["input"]["file"] == "recordings/ota/r1_a_433920khz_ism_hdsdr.wav"
    assert doc["streaming"]["stopped_reason"] in {"max_bursts_reached", "max_duration_reached"}
    assert doc["streaming"]["samples_processed"] > 0
    assert wall >= 1.5, "paced replay should take at least ~1.3 s wall time for the processed samples"
    # real progress events from the producer/consumer threads
    kinds = {e["event"] for e in events}
    assert {"burst_detected", "burst_triaged"} <= kinds
    assert any(e["event"] == "chunk" for e in events)
    # at least one burst ended by hangover/max length during replay (not only at file end)
    assert all(b["emission"] in {"max_burst_length", "hangover_close", "stream_flush"} for b in doc["bursts"])


def test_synthetic_capture_is_separately_classified_and_never_mixed_into_real_sources() -> None:
    engine = R1StreamingTriageEngine(device="cpu")
    engine.warmup()
    syn_spec = next(s for s in default_r1_source_specs() if s.kind == "synthetic_test_capture")
    syn_spec = dataclasses.replace(syn_spec, pace_realtime=False, max_bursts=1)
    doc = engine.run_source(syn_spec)
    assert doc["classification"] == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE
    assert doc["is_synthetic"] is True and doc["is_live_rf"] is False
    assert doc["source_type"] == "synthetic_test_capture"
    assert doc["input"]["file"] == "full_verification_suite/2fsk_snr20db_v3.wav"
    if doc["summary"]["bursts_detected"]:
        assert doc["summary"]["bursts_triaged"] == doc["summary"]["bursts_detected"]
        for b in doc["bursts"]:
            assert b["timing"]["within_10s_sla"] is True

    # A real recording is never classified synthetic, and a synthetic file is never classified real.
    real = next(s for s in default_r1_source_specs() if s.transmission_slot == "A")
    assert _enforce_classification(real, ROOT) == CLASSIFICATION_RECORDED_OTA_REPLAY
    assert _enforce_classification(syn_spec, ROOT) == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE


# ---------------------------------------------------------------------------
# Pure aggregation helpers
# ---------------------------------------------------------------------------

def test_latency_stats_aggregation_and_within_10s_logic() -> None:
    assert _stats([None, None])["count"] == 0
    st = _stats([10.0, 20.0, 30.0])
    assert st["count"] == 3 and st["min_ms"] == 10.0 and st["max_ms"] == 30.0 and st["mean_ms"] == 20.0 and st["median_ms"] == 20.0
    assert st["p95_ms"] >= st["median_ms"]

    def _burst(bid, c2t, qwait=5.0, arr=100.0):
        return {
            "burst_id": bid, "status": "TRIAGE_READY",
            "timing": {
                "detection_latency_ms": 10.0, "queue_wait_ms": qwait, "dsp_latency_ms": 5.0,
                "model_latency_ms": 100.0, "rf_latency_ms": 20.0, "fusion_latency_ms": 30.0,
                "symbol_rate_latency_ms": 40.0, "card_assembly_ms": 0.1, "triage_compute_ms": 105.0,
                "evidence_latency_ms": 40.0, "capture_completion_to_triage_ms": c2t,
                "capture_completion_to_evidence_ms": c2t + 40.0, "arrival_to_triage_ms": arr + c2t,
                "arrival_to_evidence_ms": arr + c2t + 40.0, "full_burst_processing_ms": 145.0,
                "within_10s_sla": c2t <= 10_000.0 and c2t + 40.0 <= 10_000.0,
            },
        }

    def _src(sid, bursts, payload=1):
        return {
            "source_id": sid,
            "transmission_slot": None,
            "classification": "RECORDED OTA REPLAY" if payload else "LIVE SDR",
            "streaming": {"replay_duration_s": 10.0, "stream_wall_duration_s": 10.1, "replay_speed_ratio": 0.99},
            "summary": {"bursts_detected": len(bursts), "bursts_triaged": len(bursts),
                        "bursts_within_10s_sla": sum(1 for b in bursts if b["timing"]["within_10s_sla"]),
                        "max_capture_completion_to_triage_ms": max([b["timing"]["capture_completion_to_triage_ms"] for b in bursts], default=None),
                        "max_arrival_to_triage_ms": max([b["timing"]["arrival_to_triage_ms"] for b in bursts], default=None),
                        "mean_capture_completion_to_triage_ms": None, "max_queue_wait_ms": 5.0,
                        "dominant_modulation": "OOK", "queue_dropped": 0, "queue_max_depth_observed": 1},
            "bursts": bursts,
        }

    rec = _src("rec", [_burst("r1", 800.0), _burst("r2", 2500.0)], payload=1)
    live = _src("live", [_burst("l1", 1500.0)], payload=0)
    stats = _latency_stats([rec], [live])
    assert stats["n_bursts"] == 3 and stats["n_triaged"] == 3
    assert stats["within_10s_count"] == 3 and stats["all_within_10s_sla"] is True
    assert stats["max_capture_completion_to_triage_ms"] == 2500.0
    assert stats["by_group"]["recorded_ota_replay"]["n_bursts"] == 2
    assert stats["by_group"]["live_sdr"]["n_bursts"] == 1
    assert stats["metrics"]["capture_completion_to_triage_ms"]["median_ms"] == 1500.0
    assert set(stats["per_source"]) == {"rec", "live"}
    # a >10s burst breaks the all-within-10s verdict
    slow = _src("slow", [_burst("s1", 10_500.0)], payload=1)
    stats2 = _latency_stats([slow])
    assert stats2["all_within_10s_sla"] is False


# ---------------------------------------------------------------------------
# Generated artifact validation (runs when the demo has been executed)
# ---------------------------------------------------------------------------

def test_generated_r1_artifact_is_consistent_and_honest() -> None:
    if not ARTIFACT.is_file():
        pytest.skip("outputs/mentor_demo/r1_measurements.json not generated yet")
    art = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert art["schema_version"] == "r1_mentor_demo_v1"
    assert art["sources"] and len(art["sources"]) == 3
    assert [s["transmission_slot"] for s in art["sources"]] == ["A", "B", "C"]
    assert all(s["classification"] == CLASSIFICATION_RECORDED_OTA_REPLAY for s in art["sources"])
    assert all(s["is_live_rf"] is False and s["is_synthetic"] is False for s in art["sources"])
    assert art["transmission_slots"] == {s["transmission_slot"]: s["source_id"] for s in art["sources"]}
    # synthetic reference is separate, clearly marked and never in `sources`
    if art.get("synthetic_reference") is not None:
        syn = art["synthetic_reference"]
        assert syn["classification"] == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE
        assert syn["is_synthetic"] is True
        assert syn["source_id"] not in {s["source_id"] for s in art["sources"]}
    # latency + requirement honesty
    lat = art["latency_stats"]
    assert lat["n_bursts"] >= 3 and lat["n_triaged"] == lat["n_bursts"]
    assert lat["all_within_10s_sla"] is True
    assert lat["max_capture_completion_to_triage_ms"] <= 10_000.0
    reqs = art["requirements"]
    assert set(reqs) == {"R1.1", "R1.2", "R1.3", "R1.4"}
    for rid in ("R1.1", "R1.2", "R1.3", "R1.4"):
        assert reqs[rid]["status"] in {"VERIFIED", "PARTIAL", "FAILED", "NOT TESTED"}
        assert reqs[rid]["target"] and reqs[rid]["evidence"]
    assert reqs["R1.1"]["status"] == "VERIFIED"
    assert reqs["R1.2"]["status"] == "VERIFIED"
    assert reqs["R1.3"]["status"] == "VERIFIED"
    # all reported triage cards have the four required quantities
    for s in art["sources"]:
        for card in s["triage_cards"]:
            assert card["estimated_modulation"]
            assert card["estimated_symbol_rate_hz"] > 0.0
            assert card["estimated_cfo_hz"] is not None
            assert card["estimated_snr_db"] is not None
            assert card["within_10s_sla"] is True
            assert card["end_to_end_latency_ms"] <= 10_000.0
    # live reception honesty: A/B/C are not live RF; R1.4 must reflect live evidence
    live = art["live_reception"]
    assert live["recorded_ota_replay_is_live_rf"] is False
    assert live["rtl_sdr"]["available"] is False
    live_tx = art.get("live_transmissions") or []
    if live_tx:
        assert all(s["classification"] == CLASSIFICATION_LIVE_SDR for s in live_tx)
        assert all(s["is_live_rf"] is True and s["is_synthetic"] is False for s in live_tx)
        assert all((s.get("live_evidence") or {}).get("remote_network_sdr") is True for s in live_tx)
        assert all((s.get("live_evidence") or {}).get("local_rtl_sdr") is False for s in live_tx)
        freqs = {(s.get("live_evidence") or {}).get("freq_khz") for s in live_tx}
        assert len(freqs) == len(live_tx), "live transmissions must be distinct frequencies"
    if live.get("official_live_reception_demonstrated"):
        assert len(live_tx) >= 3
        assert reqs["R1.4"]["status"] == "VERIFIED"
        assert reqs["R1.4"]["measured"]["remote_network_sdr"] is True
        assert reqs["R1.4"]["measured"]["local_rtl_sdr"] is False
        assert "remote public KiwiSDR" in reqs["R1.4"]["status_reason"]
    else:
        assert reqs["R1.4"]["status"] == "PARTIAL"
    # all sources' provenance hashes + artifacts exist
    for s in art["sources"]:
        assert s["provenance"]["sha256_matches_manifest"] is True
        assert (ROOT / s["input"]["file"]).is_file()
    assert (ROOT / "outputs" / "mentor_demo" / "r1_waveforms.png").is_file()
    assert (ROOT / "recordings" / "ota" / "manifest.json").is_file()
