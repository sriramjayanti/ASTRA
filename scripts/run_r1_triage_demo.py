"""
ASTRA Phase-2 R1 Demo & Verification Runner:
Live KiwiSDR (wss://) & Declared HTTPS SigMF / OTA Streaming Triage (<= 10s).

Processes 3 distinct transmissions:
  1. KiwiSDR RTTY / NAVTEX (2-FSK, 518 kHz / 14.085 MHz, with OTA fallback)
  2. KiwiSDR FT8 / PSK31 (14.074 / 14.070 MHz, with OTA fallback)
  3. Declared SigMF Capture (433 MHz ISM / SatNOGS / SigMF file)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phase2.sources import DeclaredOTASource, KiwiSDRConfig, KiwiSDRStreamSource
from phase2.streaming import BoundedBurstQueue, IQRingBuffer, StreamingBurstDetector
from phase2.triage import RapidTriageEngine


def run_source_through_triage(
    source: Any,
    triage: RapidTriageEngine,
    max_chunks: int = 8,
) -> List[Dict[str, Any]]:
    ring = IQRingBuffer(capacity_samples=262_144)
    detector = StreamingBurstDetector(threshold_db=4.0, min_burst_samples=2048, max_burst_samples=32768)
    burst_q = BoundedBurstQueue(maxsize=16)

    for chunk in source.stream_chunks(max_chunks=max_chunks):
        ring.write(chunk.samples)
        for burst in detector.feed(chunk):
            burst_q.put_nowait(burst)

    flushed = detector.flush()
    if flushed is not None:
        burst_q.put_nowait(flushed)

    # If signal was continuous and below jump threshold vs itself, triage latest ring slice
    if burst_q.qsize() == 0 and ring.available >= 2048:
        from phase2.streaming.burst_queue import DetectedBurst

        latest = ring.read_latest(min(ring.available, 32768))
        burst_q.put_nowait(
            DetectedBurst(
                burst_id=f"{getattr(source, 'source_id', 'ota')}_b0001",
                source_id=str(getattr(source, "source_id", "ota")),
                samples=latest,
                sample_rate_hz=float(getattr(source, "sample_rate_hint", 192000.0)),
                center_freq_hz=float(getattr(source, "center_freq_hz", 0.0)),
                start_sample=0,
                end_sample=len(latest),
                estimated_snr_db=10.0,
            )
        )

    results: List[Dict[str, Any]] = []
    while burst_q.qsize() > 0:
        b = burst_q.get(timeout=0.05)
        if b is None:
            break
        res = triage.triage_burst(b)
        results.append(res.to_dict())
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="ASTRA R1 Streaming Triage Runner (3 Transmissions)")
    parser.add_argument("--kiwi-host", default="", help="Optional live KiwiSDR hostname (falls back to OTA if empty/offline)")
    parser.add_argument("--sigmf-meta-url", default="", help="Optional declared HTTPS .sigmf-meta URL")
    parser.add_argument("--sigmf-data-url", default="", help="Optional declared HTTPS .sigmf-data URL")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    triage = RapidTriageEngine(device=args.device, top_k=3)
    triage.warmup()

    # Fallback files guaranteed to exist in repo for offline hall resilience
    fsk_fallback = ROOT / "full_verification_suite" / "2fsk_snr20db_v3.wav"
    psk_fallback = ROOT / "full_verification_suite" / "bpsk_snr20db_v3.wav"
    sigmf_local = ROOT / "test_signals" / "signal_01_qpsk_telemetry.sigmf-data"

    sources = []
    if args.kiwi_host:
        sources.append(
            KiwiSDRStreamSource(
                KiwiSDRConfig(host=args.kiwi_host, freq_khz=14085.0, source_id="kiwisdr_rtty_14085k"),
                fallback_ota_path=fsk_fallback,
                fallback_sample_rate_hz=192000.0,
            )
        )
        sources.append(
            KiwiSDRStreamSource(
                KiwiSDRConfig(host=args.kiwi_host, freq_khz=14074.0, source_id="kiwisdr_ft8_14074k"),
                fallback_ota_path=psk_fallback,
                fallback_sample_rate_hz=192000.0,
            )
        )
    else:
        sources.append(DeclaredOTASource(file_path=fsk_fallback, center_freq_hz=14_085_000.0, source_id="tx1_rtty_navtex_2fsk"))
        sources.append(DeclaredOTASource(file_path=psk_fallback, center_freq_hz=14_074_000.0, source_id="tx2_ft8_psk31_bpsk"))

    sources.append(
        DeclaredOTASource(
            file_path=None if (args.sigmf_meta_url and args.sigmf_data_url) else sigmf_local,
            sigmf_meta_url=args.sigmf_meta_url or None,
            sigmf_data_url=args.sigmf_data_url or None,
            center_freq_hz=433_920_000.0,
            source_id="tx3_sigmf_ism_satnogs",
        )
    )

    all_triage: List[Dict[str, Any]] = []
    for src in sources:
        res_list = run_source_through_triage(src, triage=triage, max_chunks=6)
        for r in res_list:
            print(
                f"[R1 TRIAGE] src={r['source_id']} burst={r['burst_id']} "
                f"mod={r['estimated_modulation']} ({r['confidence']:.2f}) "
                f"baud={r['estimated_symbol_rate_hz']}Hz cfo={r['estimated_cfo_hz']}Hz "
                f"snr={r['estimated_snr_db']}dB lat={r['triage_latency_ms']}ms "
                f"SLA<=10s={r['within_10s_sla']}"
            )
        all_triage.extend(res_list)

    print(json.dumps({"total_bursts_triaged": len(all_triage), "all_within_10s": all(r["within_10s_sla"] for r in all_triage)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
