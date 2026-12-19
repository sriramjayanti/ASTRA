"""R2 blind benchmark tests: eligibility, generator, CRC canary, beam policy, quick run, official artifact.

These tests exercise real ASTRA engines (CUDA if available, else CPU). The full
integration test uses a tiny quick-mode subset into pytest's tmp_path and never
overwrites the official artifacts.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from phase2.mentor_demo.r2_benchmark import (
    DATASET_DIR,
    OFFICIAL_DIR,
    R2Config,
    _blind_callable_audit,
    _sha256_bytes,
    blind_analyze_capture,
    build_blind_candidate_beam,
    evaluate_candidate,
    generate_framed_capture,
    load_r2_artifact,
    run_r2_benchmark,
    select_benchmark_modulations,
    transition_baud_candidates,
)
from phase2.modulation_registry.registry import ModulationCapabilityRegistry
from phase2.receiver.recovery_pipeline import build_crc16_frame_bits, scan_crc16_frames

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_MODS = ["BPSK", "QPSK", "8PSK", "2-FSK", "4-FSK", "MSK", "16QAM", "OOK", "4-ASK"]


# ---------------------------------------------------------------------------
# Eligibility & dynamic selection
# ---------------------------------------------------------------------------

def test_dynamic_modulation_selection_and_registry_preserved():
    sel = select_benchmark_modulations()
    assert sel["selected_modulations"] == EXPECTED_MODS
    assert sel["n_selected"] == 9 >= 8
    # trained-but-registry-flagged classes are included via recovery eligibility, documented
    assert "OOK" in sel["selected_modulations"] and "4-ASK" in sel["selected_modulations"]
    assert "OOK" in sel["excluded_trained_but_registry_l1_synthetic_flag_false"]
    # registry-only classes (not trained by current checkpoints) are excluded from the benchmark
    for m in ("DQPSK", "64QAM", "256QAM"):
        assert m in sel["excluded_registry_only_not_trained"]
        assert m not in sel["selected_modulations"]
    # broader 15-class capability is preserved in the registry
    reg = ModulationCapabilityRegistry()
    assert len(reg.list_all(include_unknown=False)) >= 15
    assert len(reg.list_eligible(min_level=5, require_synthetic=False)) >= 15


def test_blind_callable_static_audit_clean():
    audit = _blind_callable_audit()
    assert audit["violations"] == []
    names = {f["function"] for f in audit["functions"]}
    assert {"classify_capture", "evaluate_candidate", "blind_analyze_capture", "build_blind_candidate_beam"} <= names
    for f in audit["functions"]:
        sig = f["signature"].lower()
        for forbidden in ("ground_truth", "gt_", "true_baud", "true_mod"):
            assert forbidden not in sig


# ---------------------------------------------------------------------------
# CRC / frame canary (no transmitted-bit substitution)
# ---------------------------------------------------------------------------

def test_crc16_frame_canary_and_corruption_rejection():
    from astra_validation.src.crc import CRCCalculator, CRCProfile
    prof = CRCProfile(name="CRC-16-CCITT", width=16, poly=0x1021, init=0xFFFF, refin=False, refout=False, xorout=0x0000)
    assert CRCCalculator(prof).compute(b"123456789") == 0x29B1
    payload = b"ASTRA_R2"
    bits = build_crc16_frame_bits(payload)
    fv = scan_crc16_frames(bits)
    assert fv.crc_passed and fv.payload_bytes == payload
    # 180-degree inverted polarity still recovers exact payload via CRC evidence
    fv_inv = scan_crc16_frames(bits ^ 1)
    assert fv_inv.crc_passed and fv_inv.payload_bytes == payload
    # corrupted payload bit must be rejected (never fabricate a pass)
    bad = bits.copy()
    bad[45] ^= 1
    fv_bad = scan_crc16_frames(bad)
    assert fv_bad.sync_found is True and fv_bad.crc_passed is False
    # truncated bitstream rejected
    assert scan_crc16_frames(bits[:40]).crc_passed is False


# ---------------------------------------------------------------------------
# Generator determinism and real end-to-end recovery through ASTRA engines
# ---------------------------------------------------------------------------

def test_generator_deterministic_and_independent_payloads():
    payload = bytes(range(65, 73))
    iq1, m1 = generate_framed_capture("BPSK", 20.0, payload, np.random.default_rng([20261219, 555, 0, 0]), n_samples=4096, sps=8)
    iq2, m2 = generate_framed_capture("BPSK", 20.0, payload, np.random.default_rng([20261219, 555, 0, 0]), n_samples=4096, sps=8)
    assert iq1.shape == (4096,) and np.iscomplexobj(iq1)
    assert m1["payload_hex"] == payload.hex() and m1["symbol_rate_hz"] == 24000.0
    assert _sha256_bytes(iq1.tobytes()) == _sha256_bytes(iq2.tobytes()) == m1["symmetric_capture_sha256"]
    # different payload -> different waveform
    payload2 = bytes(range(70, 78))
    iq3, m3 = generate_framed_capture("BPSK", 20.0, payload2, np.random.default_rng([20261219, 555, 0, 0]), n_samples=4096, sps=8)
    assert _sha256_bytes(iq3.tobytes()) != _sha256_bytes(iq1.tobytes())
    assert m3["payload_hex"] == payload2.hex()


def test_real_astra_recovery_bpsk_qpsk():
    from astra_demodulation.src.inference import DemodulationEngine
    from astra_synchronization.src.inference import SynchronizationEngine

    sync_eng, demod_eng = SynchronizationEngine(), DemodulationEngine()
    reg = ModulationCapabilityRegistry()
    for mi, mod in enumerate(("BPSK", "QPSK")):
        payload = bytes(range(65, 73))
        iq, _ = generate_framed_capture(mod, 20.0, payload, np.random.default_rng([20261219, 556, mi, 0]), n_samples=4096, sps=8)
        ev = evaluate_candidate(iq, 192000.0, mod, 24000.0, sync_eng, demod_eng, reg)
        assert ev["crc_passed"] is True, f"{mod}: {ev['reason']}"
        assert ev["payload_hex"] == payload.hex()
        assert ev["reason"].startswith("CRC-16-CCITT PASS")
    # a wrong modulation hypothesis must not fabricate a CRC pass on this capture
    wrong = evaluate_candidate(iq, 192000.0, "BPSK", 24000.0, sync_eng, demod_eng, reg)
    assert wrong["payload_hex"] == bytes(range(65, 73)).hex() or wrong["crc_passed"] is False


# ---------------------------------------------------------------------------
# Blind candidate beam policy
# ---------------------------------------------------------------------------

class _FakeSR:
    def __init__(self, rates):
        self.top_k = [{"rank": i + 1, "rate_hz": r, "score": 100.0 - i, "samples_per_symbol": 192000.0 / r} for i, r in enumerate(rates)]


def test_candidate_beam_restricts_modulations_and_orders_pairs():
    reg = ModulationCapabilityRegistry()
    probs = {"64QAM": 0.40, "BPSK": 0.30, "QPSK": 0.15, "8PSK": 0.10, "OOK": 0.05}
    sr = _FakeSR([24000.0, 25000.0, 23000.0, 19200.0, 16000.0, 12000.0, 10000.0])
    trans = [{"rate_hz": 26000.0, "score": 5.0, "source": "transition_rate_inst_freq"},
             {"rate_hz": 22000.0, "score": 4.0, "source": "transition_rate_envelope"}]
    info = build_blind_candidate_beam(probs, sr, trans, reg, 192000.0, top_mods=4, top_bauds=6, top_k=12,
                                      allowed_modulations=EXPECTED_MODS)
    # untrained 64QAM is excluded even though it has the highest fusion probability
    mods = [m["modulation"] for m in info["modulation_candidates"]]
    assert "64QAM" not in mods
    assert mods[0] == "BPSK"
    assert set(mods) <= set(EXPECTED_MODS)
    # candidate #1 = top allowed fusion class x SR top-1
    first = info["beam"][0]
    assert (first["modulation"], first["symbol_rate_hz"]) == ("BPSK", 24000.0)
    # Top-1 modulation covers baud ranks 1..6 within K=12; beam includes multiple modulations
    b1 = [p for p in info["beam"] if p["mod_rank"] == 1]
    assert [p["baud_rank"] for p in b1] == [1, 2, 3, 4, 5, 6]
    assert {p["modulation"] for p in info["beam"]} >= {"BPSK", "QPSK"}
    # SR ranks are not displaced by transition candidates before baud rank 4
    bauds = [b["rate_hz"] for b in info["baud_candidates"]]
    assert bauds[:3] == [24000.0, 25000.0, 23000.0]
    assert 26000.0 in bauds  # transition candidate included
    assert all(p["symbol_rate_hz"] > 0 for p in info["beam"])


def test_transition_baud_candidates_blind_and_plausible():
    rng = np.random.default_rng(7)
    iq, meta = generate_framed_capture("2-FSK", 12.0, bytes(range(65, 73)), rng, n_samples=4096, sps=8)
    cands = transition_baud_candidates(iq, 192000.0)
    assert len(cands) >= 2
    rates = [c["rate_hz"] for c in cands]
    assert all(5000.0 < r < 70000.0 for r in rates)
    # transition estimator is blind: it must not know the true baud parameter from the generator
    assert all("true" not in c["source"] for c in cands)


# ---------------------------------------------------------------------------
# Tiny integration run (quick diagnostic into tmp_path) — validates schema/audit
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_quick_artifact(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r2_quick_test")
    cfg = R2Config(mode="quick", snr_levels=[20.0], per_cell=1, n_ood=1, top_k_beam=2,
                   save_captures=True, run_ood=True)
    events = []
    art = run_r2_benchmark(mode="quick", config=cfg, progress_callback=events.append, out_dir=str(tmp))
    return art, tmp, events


def test_quick_integration_schema_requirements_and_audit(tiny_quick_artifact):
    art, tmp, events = tiny_quick_artifact
    # top-level UI schema
    for key in ("run_id", "mode", "is_official_evidence", "provenance", "dataset", "classification", "recovery", "topk",
                "captures", "artifacts", "requirements", "technical_evidence", "blind_integrity", "limitations", "summary"):
        assert key in art, f"missing top-level key {key}"
    assert art["mode"] == "quick" and art["is_official_evidence"] is False
    assert art["run_id"].startswith("r2-quick-")
    # written JSON is loadable and matches returned dict
    json_path = tmp / "r2_benchmark_quick.json"
    assert json_path.exists()
    loaded = load_r2_artifact(str(json_path))
    assert loaded["run_id"] == art["run_id"]
    assert not (tmp / "r2_benchmark_official.json").exists()  # quick never writes official name
    # events
    ev_types = {e["event"] for e in events}
    assert "start" in ev_types and "done" in ev_types and "progress" in ev_types
    done = [e for e in events if e["event"] == "done"][-1]
    assert done["state"] == "DONE" and done["completed"] == done["total"]

    # dataset: 9 captures + 1 OOD, anonymous blind inputs, separated GT
    ds = art["dataset"]
    assert ds["n_signal_captures"] == 9 and ds["n_ood_captures"] == 1
    assert ds["modulations"] == EXPECTED_MODS
    assert ds["n_captures"] == 10
    blind = json.loads((tmp / "benchmark_dataset" / "blind_manifest.json").read_text(encoding="utf-8"))
    gt = json.loads((tmp / "benchmark_dataset" / "ground_truth.json").read_text(encoding="utf-8"))
    assert len(blind["captures"]) == 9 and len(gt["signal_captures"]) == 9
    allowed_keys = {"capture_id", "path", "sample_rate_hz", "n_samples", "iq_dtype", "sha256"}
    for e in blind["captures"] + blind["ood_captures"]:
        assert set(e.keys()) <= allowed_keys
        assert re.fullmatch(r"(cap|ood)_\d{4}\.npy", Path(e["path"]).name)
    assert all(g["payload_hex"] for g in gt["signal_captures"])
    assert len({g["payload_hex"] for g in gt["signal_captures"]}) == 9

    # requirements mapping is the official one (R2.1 dataset, R2.2 accuracy, R2.3 CRC, R2.4 topk)
    req = art["requirements"]
    assert set(req.keys()) == {"R2.1", "R2.2", "R2.3", "R2.4"}
    assert "Benchmark dataset" in req["R2.1"]["requirement"]
    assert "classification accuracy" in req["R2.2"]["requirement"].lower()
    assert "CRC-16 recovery" in req["R2.3"]["requirement"]
    assert "Top-K" in req["R2.4"]["requirement"]
    assert req["R2.1"]["status"] == "FAIL"  # quick subset is not official evidence (9 < 300)
    for rid in ("R2.1", "R2.2", "R2.3", "R2.4"):
        assert req[rid]["status"] in {"PASS", "FAIL", "PARTIAL"}
        assert req[rid]["actual"] and req[rid]["target"] and req[rid]["evidence"]

    # classification block
    cl = art["classification"]
    assert cl["snr_ge_10"]["fusion"]["evaluated"] == 9
    assert len(cl["by_snr"]) == 1 and cl["by_snr"][0]["snr_db"] == 20.0
    assert len(cl["by_modulation"]) == 9
    assert len(cl["confusion_matrix"]["labels"]) == 9 and len(cl["confusion_matrix"]["matrix"]) == 9
    assert {"fusion_pct", "resnet1d_pct", "spectrogram_cnn_pct"} <= set(cl["macro_f1"].keys())
    assert cl["ood"]["n"] == 1

    # recovery + topk blocks
    rec = art["recovery"]
    r12 = rec["snr_ge_12"]
    assert len(r12["by_modulation"]) == 9 and len(r12["by_modulation_top1"]) == 9
    assert r12["total_evaluated"] == 9  # SNR>=12 includes the 20 dB cell
    assert sum(m["eligible"] for m in r12["by_modulation"]) == 9
    assert all(m["eligible"] == m["passed"] + m["failed"] + m["frame_not_found"] for m in r12["by_modulation"])
    tk = art["topk"]
    assert tk["K"] == 2
    assert tk["mode_a"]["candidates_per_capture"] == 1
    assert tk["mode_b"]["K"] == 2
    assert tk["comparison"]["identical_captures"] is True
    assert tk["comparison"]["snr_ge_12"]["evaluated"] == 9
    assert tk["mode_b"]["snr_ge_12"]["passed"] >= tk["mode_a"]["snr_ge_12"]["passed"]
    assert tk["status"] in {"PASS", "PARTIAL", "FAIL"}
    assert len(tk["comparison"]["by_modulation_snr_ge_12"]) == 9

    # captures + demo evidence
    cap = art["captures"]
    assert cap["total"] == 9 and len(cap["rows"]) == 9 and len(cap["ood_rows"]) == 1
    for r in cap["rows"]:
        for key in ("capture_id", "modulation_gt", "snr_db", "pred_fusion", "top1_crc_pass", "topk_crc_pass", "topk_payload_exact", "topk_candidate_trace"):
            assert key in r
        assert r["topk_payload_exact"] == (r["topk_crc_pass"] and not r["topk_false_positive"])
    assert cap["demo"].get("success") and cap["demo"].get("difficult")
    for which in ("success", "difficult"):
        ev = cap["demo"][which]
        assert "candidate_evidence" in ev and "reference" in ev and "comparison" in ev and "predictions" in ev
        assert ev["reference"]["payload_hex"]

    # artifacts exist and are non-trivial
    for key in ("csv_captures", "csv_accuracy_vs_snr", "csv_per_mod_recovery", "csv_topk_comparison", "csv_confusion_matrix",
                "png_accuracy_vs_snr", "png_confusion_matrix", "png_per_mod_crc", "png_crc_vs_snr", "png_topk_overall", "png_topk_per_mod",
                "evidence_success_json", "evidence_difficult_json", "evidence_success_png", "evidence_difficult_png"):
        p = ROOT / art["artifacts"][key]
        assert p.exists(), f"missing artifact {key}: {p}"
        assert p.stat().st_size > 200, f"artifact too small {key}"

    # blind integrity audit
    bi = art["technical_evidence"]["blind_integrity"]
    assert bi["audit_status"] == "PASS"
    assert bi["forbidden_signals_found"] == []
    ids = {c["id"] for c in bi["checks"]}
    assert {"BI-01", "BI-02", "BI-03", "BI-04", "BI-05", "BI-06", "BI-07", "BI-08", "BI-09", "BI-10"} <= ids
    assert art["blind_integrity"]["audit_status"] == "PASS"
    # canaries recorded
    assert bi["canary"]["valid_frame_crc_pass"] is True
    assert bi["canary"]["corrupted_payload_bit_crc_rejected"] is True
    # false-positive reporting is present and reconciled
    fp = rec["false_positives"]
    assert fp["crc_pass_but_payload_mismatch"] == sum(1 for r in cap["rows"] if r["topk_false_positive"])
    assert fp["ood_noise_crc_passes"] == sum(1 for r in cap["ood_rows"] if r["topk_crc_pass"])


# ---------------------------------------------------------------------------
# Official artifact validation (runs only when the official run has completed)
# ---------------------------------------------------------------------------

def _official_path() -> Path:
    return OFFICIAL_DIR / "r2_benchmark_official.json"


@pytest.mark.skipif(not _official_path().exists(), reason="official R2 artifact not generated yet")
def test_official_artifact_schema_metrics_and_integrity():
    art = json.loads(_official_path().read_text(encoding="utf-8"))
    assert art["mode"] == "official" and art["is_official_evidence"] is True
    assert art["run_id"].startswith("r2-official-")
    ds = art["dataset"]
    assert ds["n_signal_captures"] >= 300 and ds["n_modulations"] >= 8
    assert ds["snr_levels_db"] == [0.0, 5.0, 10.0, 12.0, 15.0, 20.0]
    assert ds["duplicate_capture_count"] == 0
    assert ds["train_eval_overlap"]["overlap_count"] == 0
    assert ds["n_signal_captures"] == 324 and ds["n_ood_captures"] == 18
    assert len(art["captures"]["rows"]) == 324
    assert len(art["captures"]["ood_rows"]) == 18
    # accuracy denominators
    cl = art["classification"]
    assert cl["snr_ge_10"]["denominator"] == 216
    assert cl["snr_ge_10"]["fusion"]["evaluated"] == 216
    assert len(cl["by_snr"]) == 6
    # recovery denominators at SNR>=12: 3 SNRs * 9 mods * 6 = 162
    r12 = art["recovery"]["snr_ge_12"]
    assert r12["total_evaluated"] == 162
    assert sum(m["eligible"] for m in r12["by_modulation"]) == 162
    assert r12["total_passed"] == sum(m["passed"] for m in r12["by_modulation"])
    # R2.3 status must be strict
    all80 = all(m["crc_rate_pct"] >= 80.0 for m in r12["by_modulation"])
    assert r12["status"] == ("PASS" if all80 else "FAIL")
    assert art["requirements"]["R2.3"]["status"] == r12["status"]
    # R2.4 consistency
    tk = art["topk"]
    c = tk["comparison"]["snr_ge_12"]
    assert c["evaluated"] == 162
    assert c["top1_crc_rate_pct"] == round(c["top1_passed"] / 162 * 100.0, 2)
    assert c["topk_crc_rate_pct"] == round(c["topk_passed"] / 162 * 100.0, 2)
    assert abs(c["absolute_improvement_pp"] - round(c["topk_crc_rate_pct"] - c["top1_crc_rate_pct"], 2)) < 1e-6
    assert tk["mode_b"]["snr_ge_12"]["passed"] >= tk["mode_a"]["snr_ge_12"]["passed"]
    assert tk["status"] in {"PASS", "PARTIAL", "FAIL"}
    assert art["requirements"]["R2.4"]["status"] == tk["status"]
    # R2.1/R2.2 consistency with measured data
    assert art["requirements"]["R2.1"]["status"] == "PASS"
    exp22 = "PASS" if cl["snr_ge_10"]["fusion"]["accuracy_pct"] >= 90.0 else "FAIL"
    assert art["requirements"]["R2.2"]["status"] == exp22
    # integrity + provenance
    bi = art["technical_evidence"]["blind_integrity"]
    assert bi["audit_status"] == "PASS" and bi["forbidden_signals_found"] == []
    prov = art["provenance"]
    assert prov["git_commit"] and prov["dataset_hash_sha256"] and prov["config_hash_sha256"]
    assert prov["checkpoints"]["resnet1d"]["sha256"] and prov["checkpoints"]["spectrogram_cnn"]["sha256"]
    assert prov["fusion_loaded"]["config_matches_deployed"] is True
    assert prov["symbol_rate_estimator_loaded"]["ranker_fitted"] is True
    # demo evidence present with full candidate evidence
    demo = art["captures"]["demo"]
    assert demo["success"].get("capture_id") and demo["difficult"].get("capture_id")
    assert demo["success"]["capture_id"] != demo["difficult"]["capture_id"]
    for which in ("success", "difficult"):
        assert demo[which].get("candidate_evidence"), f"missing candidate evidence in demo.{which}"
        assert demo[which]["reference"]["payload_hex"]
    # success demo is a genuine verified recovery when any recovery success exists
    any_success = any(r["topk_payload_exact"] for r in art["captures"]["rows"])
    if any_success:
        assert demo["success"]["comparison"]["topk_payload_exact"] is True
    assert demo["difficult"]["comparison"]["topk_payload_exact"] is False
    # artifacts on disk
    for key in ("json", "csv_captures", "csv_accuracy_vs_snr", "csv_per_mod_recovery", "csv_topk_comparison", "csv_confusion_matrix",
                "png_accuracy_vs_snr", "png_confusion_matrix", "png_per_mod_crc", "png_crc_vs_snr", "png_topk_overall", "png_topk_per_mod",
                "dataset_manifest", "ground_truth", "blind_manifest", "evidence_success_json", "evidence_difficult_json",
                "evidence_success_png", "evidence_difficult_png"):
        p = ROOT / art["artifacts"][key]
        assert p.exists() and p.stat().st_size > 100, f"missing/small artifact {key}: {p}"
    # dataset files on disk: 324 signal + 18 OOD, anonymous
    cap_files = sorted((DATASET_DIR / "captures").glob("*.npy"))
    ood_files = sorted((DATASET_DIR / "ood_captures").glob("*.npy"))
    assert len(cap_files) == 324 and len(ood_files) == 18
    assert all(re.fullmatch(r"cap_\d{4}\.npy", p.name) for p in cap_files)
    assert all(re.fullmatch(r"ood_\d{4}\.npy", p.name) for p in ood_files)


@pytest.mark.skipif(not (DATASET_DIR / "blind_manifest.json").exists(), reason="official dataset not generated yet")
def test_single_capture_demo_blind_then_reveal():
    from phase2.mentor_demo.r2_benchmark import run_single_capture_demo
    blind = json.loads((DATASET_DIR / "blind_manifest.json").read_text(encoding="utf-8"))
    cid = blind["captures"][0]["capture_id"]
    res_blind = run_single_capture_demo(cid, reveal_reference=False)
    assert res_blind["reference_revealed"] is False
    assert "reference" not in res_blind
    assert res_blind["blind_analysis"]["capture_id"] == cid
    assert res_blind["blind_analysis"]["candidates"]
    res_reveal = run_single_capture_demo(cid, reveal_reference=True)
    assert res_reveal["reference_revealed"] is True and res_reveal["reference"]["capture_id"] == cid
    assert "comparison" in res_reveal
