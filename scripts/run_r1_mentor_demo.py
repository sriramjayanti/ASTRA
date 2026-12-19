"""
ASTRA R1 Mentor Demo Runner.

Runs the R1 live/OTA streaming burst-triage demo end-to-end and writes:
  * outputs/mentor_demo/r1_measurements.json   (schema r1_mentor_demo_v1)
  * outputs/mentor_demo/r1_waveforms.png       (waveform + power-vs-time + burst evidence)

What it does (all real, no simulated progress bars):
  1. Loads the three distinct real recorded OTA captures from recordings/ota/manifest.json
     (RECORDED OTA REPLAY) and streams them through the real pipeline:
     DeclaredOTASource -> IQRingBuffer -> StreamingBurstDetector -> BoundedBurstQueue ->
     consumer thread: RapidTriageEngine (DSP + RF family + ASTRAFusionEngine 1D/2D fusion +
     SymbolRateEstimator XGBoost) + direct ASTRAFusionEngine.predict_1d_only / predict_2d_only.
     Recorded replay is paced to the original sample rate; capture completion is the arrival
     time of the burst's last sample.
  2. Includes one clearly separated SYNTHETIC TEST CAPTURE as `synthetic_reference` only.
  3. Probes real live-SDR availability:
       - RTL-SDR: Python module / CLI tools / USB PnP query; reported honestly as unavailable
         in this environment (no RTL-SDR attached; never fabricated).
       - KiwiSDR: connects to a public KiwiSDR over WebSocket and requests real IQ frames.
  4. Optional live transmissions (`--live-transmissions`, default ON when the KiwiSDR probe
     succeeds): captures distinct frequencies (default 14.074, 10.000 and 15.000 MHz; chosen
     after a real spectral activity scan) as LIVE SDR (remote public KiwiSDR, receive-only;
     NOT local RTL-SDR). If 3 valid distinct live transmissions are captured and triaged,
     live_reception.official_live_reception_demonstrated is set true and R1.4 is marked
     VERIFIED with explicit remote-network-SDR disclosure; otherwise R1.4 stays PARTIAL.

Usage:
  .venv\\Scripts\\python.exe scripts\\run_r1_mentor_demo.py
  .venv\\Scripts\\python.exe scripts\\run_r1_mentor_demo.py --no-live-transmissions
  .venv\\Scripts\\python.exe scripts\\run_r1_mentor_demo.py --live-freqs 14074,10000,15000 --live-seconds 10
  .venv\\Scripts\\python.exe scripts\\run_r1_mentor_demo.py --kiwi-host kiwisdr.owdjim.gen.nz:8073
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase2.mentor_demo.r1_engine import (  # noqa: E402
    CLASSIFICATION_LIVE_SDR,
    CLASSIFICATION_RECORDED_OTA_REPLAY,
    CLASSIFICATION_SYNTHETIC_TEST_CAPTURE,
    DEFAULT_LIVE_TRANSMISSION_PLAN,
    render_waveform_png,
    run_r1_demo,
    write_measurements_json,
)

KNOWN_LIVE_LABELS = {
    14074.0: "LIVE KiwiSDR 14.074 MHz - 20m FT8 / digital",
    10000.0: "LIVE KiwiSDR 10.000 MHz - WWV time/frequency beacon (30m)",
    15000.0: "LIVE KiwiSDR 15.000 MHz - WWV time/frequency beacon (19m)",
    5000.0: "LIVE KiwiSDR 5.000 MHz - WWV time/frequency beacon (60m)",
    14085.0: "LIVE KiwiSDR 14.085 MHz - 20m RTTY / digital",
    7074.0: "LIVE KiwiSDR 7.074 MHz - 40m FT8 / digital",
}


def _parse_kiwi_host(value: str) -> Optional[Tuple[str, int, float]]:
    if not value:
        return None
    parts = value.replace("wss://", "").replace("ws://", "").rstrip("/").split(":")
    host = parts[0]
    port = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 8073
    return host, port, 14074.0


def _build_live_plan(freqs_arg: str, seconds: float) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    for i, raw in enumerate([f for f in freqs_arg.split(",") if f.strip()]):
        try:
            freq = float(raw.strip())
        except ValueError:
            continue
        label = KNOWN_LIVE_LABELS.get(round(freq, 3), f"LIVE KiwiSDR {freq:g} kHz")
        plan.append({"freq_khz": freq, "label": label, "seconds": float(seconds), "slot": f"L{i + 1}"})
    return plan


def _print_progress(ev: Dict[str, Any]) -> None:
    e = ev.get("event")
    if e == "source_start":
        print(f"[source] start {ev.get('source_id')} ({ev.get('source_index', 0) + 1}/{ev.get('source_total', '?')})", flush=True)
    elif e == "burst_detected":
        print(f"  [detect] {ev.get('burst_id')} start={ev.get('start_ms')} ms end={ev.get('end_ms')} ms "
              f"emission={ev.get('emission')} snr={ev.get('estimated_snr_db')} dB", flush=True)
    elif e == "burst_triaged":
        print(f"  [triage] {ev.get('burst_id')} mod={ev.get('estimated_modulation')} "
              f"baud={ev.get('estimated_symbol_rate_hz')} Hz c2t={ev.get('capture_completion_to_triage_ms')} ms "
              f"qwait={ev.get('queue_wait_ms')} ms within10s={ev.get('within_10s_sla')}", flush=True)
    elif e == "burst_error":
        print(f"  [ERROR] {ev.get('burst_id')}: {ev.get('error')}", flush=True)
    elif e == "source_done":
        print(f"[source] done {ev.get('source_id')} class={ev.get('classification')} "
              f"bursts={ev.get('bursts_detected')} triaged={ev.get('bursts_triaged')} elapsed={ev.get('elapsed_s')}s", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ASTRA R1 Mentor Demo (recorded OTA replay + optional live KiwiSDR)")
    parser.add_argument("--device", default="cpu", help="cpu or cuda (default cpu)")
    parser.add_argument("--output-json", default="outputs/mentor_demo/r1_measurements.json")
    parser.add_argument("--output-png", default="outputs/mentor_demo/r1_waveforms.png")
    parser.add_argument("--no-synthetic", action="store_true", help="do not include the separate SYNTHETIC TEST CAPTURE reference")
    parser.add_argument("--no-kiwisdr-probe", action="store_true", help="skip the public KiwiSDR availability probe")
    parser.add_argument("--no-live-transmissions", action="store_true", help="do not run live KiwiSDR transmission captures (recorded A/B/C only)")
    parser.add_argument("--live-freqs", default="14074,10000,15000", help="comma-separated kHz for live KiwiSDR captures")
    parser.add_argument("--live-seconds", type=float, default=8.0, help="seconds per live capture (default 8)")
    parser.add_argument("--kiwi-host", default="", help="optional explicit KiwiSDR host[:port] (e.g. kiwisdr.owdjim.gen.nz:8073)")
    parser.add_argument("--no-pnp", action="store_true", help="skip Windows PnP USB query for RTL-SDR detection")
    parser.add_argument("--quiet", action="store_true", help="suppress per-burst progress output")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")
    warnings.filterwarnings("ignore", category=UserWarning)

    kiwisdr_hosts = None
    parsed = _parse_kiwi_host(args.kiwi_host)
    if parsed is not None:
        kiwisdr_hosts = [parsed]
    live_plan = None
    if not args.no_live_transmissions:
        live_plan = _build_live_plan(args.live_freqs, args.live_seconds)
        if not live_plan:
            live_plan = [dict(p) for p in DEFAULT_LIVE_TRANSMISSION_PLAN]
            for p in live_plan:
                p["seconds"] = float(args.live_seconds)

    t0 = time.perf_counter()
    print("ASTRA R1 Mentor Demo - starting real streaming/triage run", flush=True)
    print(f"  recorded OTA sources: recordings/ota/manifest.json (3 real recordings, RECORDED OTA REPLAY)", flush=True)
    print(f"  synthetic reference: {'disabled' if args.no_synthetic else 'included separately as SYNTHETIC TEST CAPTURE'}", flush=True)
    print(f"  live KiwiSDR probe: {'disabled' if args.no_kiwisdr_probe else 'enabled'}", flush=True)
    if live_plan is None:
        live_plan_txt = "disabled (recorded only)"
    else:
        live_plan_txt = ", ".join(f"{p['freq_khz']:g} kHz x {p['seconds']:g}s" for p in live_plan)
    print(f"  live transmissions: {live_plan_txt}", flush=True)

    artifact = run_r1_demo(
        device=args.device,
        include_synthetic=not args.no_synthetic,
        progress_callback=None if args.quiet else _print_progress,
        root=ROOT,
        probe_kiwisdr=not args.no_kiwisdr_probe,
        kiwisdr_hosts=kiwisdr_hosts,
        probe_pnp=not args.no_pnp,
        live_transmission_plan=live_plan,
        live_seconds=args.live_seconds,
    )
    json_path = write_measurements_json(artifact, args.output_json, root=ROOT)
    png_path = render_waveform_png(artifact, args.output_png, root=ROOT)
    elapsed = time.perf_counter() - t0

    # ---- console summary -------------------------------------------------
    reqs = artifact["requirements"]
    lat = artifact["latency_stats"]["metrics"]
    print("\n================ R1 SUMMARY ================", flush=True)
    for s in artifact["sources"]:
        sm = s["summary"]
        slot = s.get("transmission_slot") or "-"
        print(f"[{slot}] {s['source_id']} | {s['classification']} | fs={s['input']['sample_rate_hz']:g} Hz | "
              f"centre={(s['input'].get('center_freq_hz') or 0)/1e6:g} MHz | bursts={sm['bursts_detected']} triaged={sm['bursts_triaged']} | "
              f"max capture->triage={sm['max_capture_completion_to_triage_ms']} ms | dominant={sm['dominant_modulation']} | "
              f"replay={s['streaming']['replay_duration_s']}s wall={s['streaming']['stream_wall_duration_s']}s ratio={s['streaming']['replay_speed_ratio']}", flush=True)
        for card in s["triage_cards"]:
            print(f"     {card['burst_id']}: {card['estimated_modulation']} conf={card['confidence']} baud={card['estimated_symbol_rate_hz']} Hz "
                  f"CFO={card['estimated_cfo_hz']} Hz SNR={card['estimated_snr_db']} dB | c2t={card['end_to_end_latency_ms']} ms "
                  f"(qwait={card['queue_wait_ms']} ms, triage={card['triage_compute_ms']} ms) within10s={card['within_10s_sla']}", flush=True)
    for s in artifact.get("live_transmissions") or []:
        sm = s["summary"]
        ev = s.get("live_evidence") or {}
        lc = ev.get("live_check") or {}
        print(f"[{s.get('transmission_slot') or '-'}] {s['source_id']} | {s['classification']} | host={ev.get('host')}:{ev.get('port')} "
              f"freq={ev.get('freq_khz')} kHz | samples={ev.get('samples_received')} (obs rate {ev.get('observed_sample_rate_hz')} Hz) "
              f"mean={ev.get('mean_power_dbfs')} dBFS | bursts={sm['bursts_detected']} triaged={sm['bursts_triaged']} | "
              f"max capture->triage={sm['max_capture_completion_to_triage_ms']} ms | valid_for_r14={lc.get('valid_for_r14')}", flush=True)
        for card in s["triage_cards"]:
            print(f"     {card['burst_id']}: {card['estimated_modulation']} conf={card['confidence']} baud={card['estimated_symbol_rate_hz']} Hz "
                  f"CFO={card['estimated_cfo_hz']} Hz SNR={card['estimated_snr_db']} dB | c2t={card['end_to_end_latency_ms']} ms "
                  f"(qwait={card['queue_wait_ms']} ms) within10s={card['within_10s_sla']}", flush=True)
    syn = artifact.get("synthetic_reference")
    if syn:
        sm = syn["summary"]
        print(f"[SYN] {syn['source_id']} | {syn['classification']} | bursts={sm['bursts_detected']} triaged={sm['bursts_triaged']} "
              f"(separate; NOT counted as real OTA)", flush=True)
    print("\n--- latency stats (n_triaged=%s / n_bursts=%s, scope=%s) ---" % (artifact["latency_stats"]["n_triaged"], artifact["latency_stats"]["n_bursts"], artifact["latency_stats"]["scope"]), flush=True)
    for key in ("detection_latency_ms", "queue_wait_ms", "dsp_latency_ms", "model_latency_ms", "rf_latency_ms", "fusion_latency_ms",
                "symbol_rate_latency_ms", "triage_compute_ms", "evidence_latency_ms", "capture_completion_to_triage_ms", "arrival_to_triage_ms"):
        st = lat.get(key) or {}
        print(f"  {key:38s} mean={st.get('mean_ms')} p95={st.get('p95_ms')} max={st.get('max_ms')} (n={st.get('count')})", flush=True)
    print("\n--- requirements ---", flush=True)
    for rid in ("R1.1", "R1.2", "R1.3", "R1.4"):
        r = reqs[rid]
        print(f"  {rid} [{r['status']}] {r['title']}", flush=True)
        print(f"       {r['status_reason'][:260]}", flush=True)
    live = artifact.get("live_reception") or {}
    kiwi = live.get("kiwisdr") or {}
    rtl = live.get("rtl_sdr") or {}
    print("\n--- live reception ---", flush=True)
    print(f"  RTL-SDR: available={rtl.get('available')} ({rtl.get('error')})", flush=True)
    print(f"  KiwiSDR probe: reachable={kiwi.get('reachable')} iq_received={kiwi.get('iq_received')} "
          f"host={kiwi.get('host')} samples={kiwi.get('samples_received')}", flush=True)
    print(f"  official_live_reception_demonstrated={live.get('official_live_reception_demonstrated')} "
          f"live_transmissions_valid={live.get('live_transmissions_valid')}/{live.get('live_transmissions_attempted')}", flush=True)
    print(f"\nARTIFACTS: {json_path} | {png_path} | wall={elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
