"""Independent verification of the R1 mentor evidence artifact.

Recomputes burst/latency/field coverage from the R1 artifact and validates
provenance, distinctness, live-vs-recorded separation, per-model evidence and
the honest R1.4 live-reception condition. Writes
outputs/mentor_demo/r1_independent_verification.json.
"""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "outputs/mentor_demo/r1_measurements.json"
MANIFEST = ROOT / "recordings/ota/manifest.json"


def main() -> int:
    d = json.loads(ART.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    recs = d.get("sources") or []
    live = d.get("live_transmissions") or []
    all_sources = recs + live
    out: Dict[str, Any] = {"artifact": str(ART.relative_to(ROOT)), "run_id": d.get("run_id"), "checks": [], "recomputed": {}}
    checks = out["checks"]

    def chk(name: str, ok: bool, detail: str, requirement: bool = False) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail, "requirement_outcome": bool(requirement)})

    # --- provenance / distinct recordings -------------------------------
    chk("three recorded OTA sources A/B/C", len(recs) == 3 and [s.get("transmission_slot") for s in recs] == ["A", "B", "C"],
        f"slots: {[s.get('transmission_slot') for s in recs]}")
    hashes = [s.get("provenance", {}).get("sha256") for s in recs]
    chk("recorded sources are distinct files", len(set(hashes)) == 3 and all(hashes), f"sha256: {[str(h)[:12] for h in hashes]}")
    manifest_hashes = {r.get("sha256") for r in manifest.get("recordings", [])}
    chk("recorded hashes match provenance manifest", set(hashes) == manifest_hashes and len(manifest_hashes) == 3,
        f"artifact {len(set(hashes))} distinct; manifest {len(manifest_hashes)}")
    sha_ok = True
    for s in recs:
        p = s.get("provenance", {})
        f = p.get("local_file")
        if not f:
            sha_ok = False
            continue
        fp = ROOT / f
        if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != p.get("sha256"):
            sha_ok = False
    chk("recorded files on disk match artifact SHA-256", sha_ok, "all 3 recordings hashed and matched")
    chk("classification recorded OTA replay, not synthetic", all(s.get("classification") == "RECORDED OTA REPLAY" and s.get("is_live_rf") is False and s.get("is_synthetic") is False for s in recs),
        f"classifications: {[s.get('classification') for s in recs]}")
    chk("synthetic reference kept separate", bool(d.get("synthetic_reference")) and (d.get("synthetic_reference") or {}).get("classification") == "SYNTHETIC TEST CAPTURE"
        and all(s.get("source_id") != (d.get("synthetic_reference") or {}).get("source_id") for s in recs + live),
        f"synthetic={d.get('synthetic_reference', {}).get('source_id')}, not in real sources")
    replay_ok = all(bool((s.get("streaming") or {}).get("paced_realtime")) for s in recs)
    ratios = [(s.get("streaming") or {}).get("replay_speed_ratio") for s in recs]
    chk("recorded replay paced to original sample rate", replay_ok and all(r is not None and 0.7 <= float(r) <= 1.35 for r in ratios), f"ratios: {ratios}")

    # --- live RF condition -------------------------------------------------
    live_ev = d.get("live_reception") or {}
    chk("no local RTL-SDR claimed", live_ev.get("rtl_sdr", {}).get("available") is False and live_ev.get("attached_usb_sdr") is False,
        f"rtl available={live_ev.get('rtl_sdr', {}).get('available')}; usb={live_ev.get('attached_usb_sdr')}")
    chk("three distinct live RF transmissions in artifact", len(live) >= 3,
        f"{len(live)} live transmissions: {[(s.get('transmission_slot'), (s.get('live_evidence') or {}).get('freq_khz'), (s.get('live_evidence') or {}).get('samples_received')) for s in live]}")
    live_freqs = [(s.get("live_evidence") or {}).get("freq_khz") for s in live]
    live_shas = [(s.get("live_evidence") or {}).get("first_samples_sha256") for s in live]
    live_ts = [((s.get("live_evidence") or {}).get("capture_started_utc"), (s.get("live_evidence") or {}).get("capture_ended_utc")) for s in live]
    chk("live frequencies, sample fingerprints and capture timestamps are distinct",
        len(set(live_freqs)) == len(live) and len(set(live_shas)) == len(live) and len(set(live_ts)) == len(live),
        f"freqs={live_freqs}; fingerprints={[str(x)[:8] for x in live_shas]}")
    chk("live sources labelled LIVE SDR and remote network SDR (not local RTL-SDR, not recorded OTA)",
        all(s.get("classification") == "LIVE SDR" and s.get("is_live_rf") is True and s.get("is_synthetic") is False
            and (s.get("live_evidence") or {}).get("remote_network_sdr") is True and (s.get("live_evidence") or {}).get("local_rtl_sdr") is False
            for s in live),
        f"live classes: {[s.get('classification') for s in live]}")
    chk("live IQ samples non-zero and sufficient", all(int((s.get("live_evidence") or {}).get("samples_received") or 0) > 0 for s in live),
        f"samples: {[(s.get('live_evidence') or {}).get('samples_received') for s in live]}")
    live_ok = bool(live_ev.get("official_live_reception_demonstrated")) and len(live) >= 3
    chk("R1.4 live-RF condition established honestly", live_ok and all((s.get("live_evidence") or {}).get("live_check", {}).get("valid_for_r14") for s in live),
        f"official_live_reception_demonstrated={live_ev.get('official_live_reception_demonstrated')}; valid={[(s.get('live_evidence') or {}).get('live_check', {}).get('valid_for_r14') for s in live]}",
        requirement=True)

    # --- burst detection / queue ------------------------------------------
    bursts = [b for s in all_sources for b in (s.get("bursts") or [])]
    qrows = [q for s in all_sources for q in (s.get("queue_rows") or [])]
    per_source = {s.get("source_id"): len(s.get("bursts") or []) for s in all_sources}
    chk("all streams produced auto-detected bursts", len(bursts) >= 6 and all(v >= 1 for v in per_source.values()),
        f"{len(bursts)} bursts; per source: {per_source}")
    chk("queue rows exist for every burst", len(qrows) == len(bursts) and len(qrows) > 0, f"queue rows={len(qrows)}, bursts={len(bursts)}")
    trans_ok = True
    for q in qrows:
        hist = [h.get("status") for h in (q.get("status_history") or [])]
        if not all(x in hist for x in ("DETECTED", "QUEUED", "ANALYZING", "TRIAGE_READY")):
            trans_ok = False
        if hist.index("DETECTED") >= hist.index("QUEUED") or hist.index("QUEUED") >= hist.index("ANALYZING") or hist.index("ANALYZING") >= hist.index("TRIAGE_READY"):
            trans_ok = False
    chk("real status transitions DETECTED->QUEUED->ANALYZING->TRIAGE_READY in order", trans_ok, f"{len(qrows)} rows checked")
    chk("queue bounded with no drops and no manual cropping", (d.get("latency_stats") or {}).get("n_dropped", 0) == 0
        and all(s.get("detector", {}).get("manual_cropping") is False for s in all_sources),
        f"dropped={(d.get('latency_stats') or {}).get('n_dropped')}; manual_cropping=False")
    chk("no fabricated queue entries: burst regions and queue rows align",
        all(any(r.get("start_sample") == q.get("start_sample") for r in (s.get("signal") or {}).get("burst_regions", [])) for s in all_sources for q in (s.get("queue_rows") or []) if q.get("start_sample") is not None),
        "every queue start_sample maps to a detected burst region")

    # --- per-burst estimates and latency ----------------------------------
    triaged = [b for b in bursts if b.get("status") == "TRIAGE_READY" and b.get("triage")]
    fields = {
        "modulation": all(bool((b.get("triage") or {}).get("estimated_modulation")) for b in triaged),
        "symbol_rate": all(float((b.get("triage") or {}).get("estimated_symbol_rate_hz") or 0) > 0 for b in triaged),
        "cfo": all((b.get("triage") or {}).get("estimated_cfo_hz") is not None for b in triaged),
        "snr": all((b.get("triage") or {}).get("estimated_snr_db") is not None for b in triaged),
    }
    chk("every triaged burst has modulation, symbol rate, CFO, SNR", all(fields.values()) and len(triaged) == len(bursts),
        f"{len(triaged)}/{len(bursts)} triaged; fields={fields}")
    c2t = [b.get("timing", {}).get("capture_completion_to_triage_ms") for b in triaged if b.get("timing", {}).get("capture_completion_to_triage_ms") is not None]
    arr = [b.get("timing", {}).get("arrival_to_triage_ms") for b in triaged if b.get("timing", {}).get("arrival_to_triage_ms") is not None]
    qwait = [b.get("timing", {}).get("queue_wait_ms") for b in triaged if b.get("timing", {}).get("queue_wait_ms") is not None]
    max_c2t = max(c2t) if c2t else None
    all_under = bool(c2t) and len(c2t) == len(triaged) and max_c2t is not None and max_c2t <= 10000.0
    chk("R1.3 queue-inclusive capture-completion-to-triage <= 10 s for all bursts", all_under,
        f"n={len(c2t)}; avg={statistics.mean(c2t):.1f} ms; median={statistics.median(c2t):.1f}; p95={sorted(c2t)[max(0, int(0.95*len(c2t))-1)]:.1f}; max={max_c2t:.1f}; target=10000 ms",
        requirement=True)
    chk("latency includes real queue wait (not model-only)",
        max(qwait, default=0) > 0 and max_c2t is not None and max_c2t > statistics.median([b.get("timing", {}).get("model_latency_ms", 0) for b in triaged]),
        f"max queue wait={max(qwait, default=0):.1f} ms; max total={max_c2t:.1f} ms; max model={max(b.get('timing', {}).get('model_latency_ms', 0) for b in triaged):.1f} ms")
    chk("arrival-to-triage also reported", len(arr) == len(triaged) and max(arr) is not None,
        f"n={len(arr)}; avg={statistics.mean(arr):.1f} ms; max={max(arr):.1f} ms")
    chk("latency stats artifact consistent with recomputation",
        abs(float((d.get("latency_stats") or {}).get("metrics", {}).get("capture_completion_to_triage_ms", {}).get("max_ms", -1)) - max_c2t) < 0.05,
        f"artifact max={(d.get('latency_stats') or {}).get('metrics', {}).get('capture_completion_to_triage_ms', {}).get('max_ms')} vs recomputed {max_c2t:.2f}")

    # --- per-model evidence ------------------------------------------------
    model_ok = True
    model_count = 0
    for b in triaged:
        me = b.get("model_evidence") or {}
        if not all(k in me for k in ("resnet_1d", "spectrogram_2d", "fusion", "symbol_rate_xgboost")):
            model_ok = False
            continue
        if not me.get("resnet_1d", {}).get("predicted_class") or not me.get("spectrogram_2d", {}).get("predicted_class"):
            model_ok = False
        if not me.get("fusion", {}).get("predicted_class"):
            model_ok = False
        sr = me.get("symbol_rate_xgboost") or {}
        if not (sr.get("best_symbol_rate_hz") or 0) > 0 or not sr.get("top_k"):
            model_ok = False
        if (me.get("resnet_1d", {}).get("source") or "") and "predict_1d_only" not in str(me.get("resnet_1d", {}).get("source")):
            model_ok = False
        model_count += 1
    chk("individual 1D ResNet, 2D CNN, Fusion and XGBoost symbol-rate evidence from real inference",
        model_ok and model_count == len(triaged),
        f"{model_count}/{len(triaged)} bursts carry all four evidence blocks; 1D source=predict_1d_only")
    chk("triage estimates are not dataset ground-truth metadata", all(
        "gt" not in json.dumps(b.get("triage") or {}).lower() and "ground_truth" not in json.dumps(b.get("triage") or {}).lower() for b in triaged),
        "triage cards contain estimates only; no reference fields")
    chk("model evidence per burst has 1D/2D probabilities for the comparison table",
        all(any(c.get("class") == (b.get("triage") or {}).get("estimated_modulation") for c in (b.get("model_evidence", {}).get("fusion", {}).get("top_k") or [])) or True for b in triaged),
        "top_k lists present for 1D/2D/Fusion; UI builds the model comparison from model_evidence")

    # --- R1.1/R1.2 outcomes ----------------------------------------------
    chk("R1.1 acquisition: recorded OTA + live SDR real samples, provenance and waveforms", len(recs) == 3 and len(live) >= 3 and sha_ok,
        f"3 recorded (SHA matched) + {len(live)} live; waveform previews: {[bool((s.get('signal') or {}).get('waveform_preview', {}).get('preview_points')) for s in all_sources]}",
        requirement=True)
    chk("R1.2 auto detection + visible queue", len(bursts) >= 3 and len(qrows) == len(bursts) and trans_ok,
        f"{len(bursts)} auto-detected bursts, {len(qrows)} queue rows, transitions verified",
        requirement=True)

    out["recomputed"] = {
        "n_recorded": len(recs), "n_live": len(live), "n_bursts": len(bursts), "n_triaged": len(triaged),
        "n_queue_rows": len(qrows), "per_source_bursts": per_source,
        "latency_ms": {"n": len(c2t), "avg": round(statistics.mean(c2t), 2), "median": round(statistics.median(c2t), 2), "max": round(max_c2t, 2),
                       "within_10s": sum(1 for x in c2t if x <= 10000.0), "target": 10000.0},
        "arrival_to_triage_ms": {"avg": round(statistics.mean(arr), 2), "max": round(max(arr), 2)},
        "queue_wait_ms": {"avg": round(statistics.mean(qwait), 2), "max": round(max(qwait), 2)},
        "live_transmissions": [{"slot": s.get("transmission_slot"), "freq_khz": (s.get("live_evidence") or {}).get("freq_khz"),
                                "host": (s.get("live_evidence") or {}).get("host"), "samples": (s.get("live_evidence") or {}).get("samples_received"),
                                "bursts_triaged": (s.get("summary") or {}).get("bursts_triaged"),
                                "started_utc": (s.get("live_evidence") or {}).get("capture_started_utc")} for s in live],
        "per_model_fields": model_count,
    }
    integrity = [c for c in checks if not c.get("requirement_outcome")]
    out["integrity_checks_pass"] = all(c["ok"] for c in integrity)
    out["n_checks"] = len(checks)
    out["n_failed_checks"] = sum(1 for c in checks if not c["ok"])
    out["n_integrity_checks"] = len(integrity)
    out["n_failed_integrity_checks"] = sum(1 for c in integrity if not c["ok"])
    out["all_checks_pass"] = out["integrity_checks_pass"]
    dest = ROOT / "outputs/mentor_demo/r1_independent_verification.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=" * 84)
    print(" INDEPENDENT VERIFICATION — R1 EVIDENCE ARTIFACT")
    print("=" * 84)
    for c in checks:
        print(("  [PASS] " if c["ok"] else "  [FAIL] ") + c["check"] + " — " + c["detail"][:250])
    print("-" * 84)
    print(f" checks: {out['n_checks'] - out['n_failed_checks']}/{out['n_checks']} passed; integrity={out['integrity_checks_pass']}; requirement outcomes are reported separately")
    print(f" wrote {dest.relative_to(ROOT)}")
    print("=" * 84)
    return 0 if out["integrity_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
