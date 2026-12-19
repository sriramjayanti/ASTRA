"""
ASTRA NFR CPU Performance Benchmark: 1 second @ 1 MS/s (1,000,000 IQ samples).
Target: < 30.0 seconds on laptop CPU with full-capture burst scanning (zero silent prefix truncation).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.signal import upfirdn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_synthetic.modulation import root_raised_cosine_filter
from phase2.receiver import UnifiedRecoveryPipeline, build_crc16_frame_bits


def main() -> int:
    fs = 1_000_000.0
    n_total = 1_000_000
    sps = 20  # 50 kBd burst
    rng = np.random.default_rng(2026)

    # Full 1-second capture with noise + an active 50 ms BPSK framed burst at offset 420,000
    iq = (rng.standard_normal(n_total) + 1j * rng.standard_normal(n_total)).astype(np.complex64) * 0.08
    frame = build_crc16_frame_bits(b"ASTRA_1MSPS_TEST")
    pad = rng.integers(0, 2, size=64, dtype=np.uint8)
    bits = np.concatenate([pad, frame, pad, frame, pad, frame, pad]).astype(np.uint8)
    syms = (1.0 - 2.0 * bits.astype(np.float64)).astype(np.complex128)
    taps = root_raised_cosine_filter(beta=0.35, span_symbols=8, sps=sps)
    burst = upfirdn(taps, syms, up=sps).astype(np.complex64)
    burst = burst / (np.sqrt(np.mean(np.abs(burst) ** 2)) + 1e-12) * 1.5
    offset = 420_000
    iq[offset : offset + len(burst)] += burst

    pipe = UnifiedRecoveryPipeline(device="cpu", top_k=3)
    pipe.warmup()

    t0 = time.perf_counter()
    res = pipe.analyze(iq, sample_rate_hz=fs, analysis_id="perf_1msps", source_id="perf_1msps", top_k=3)
    elapsed_s = time.perf_counter() - t0

    report = {
        "sample_count": n_total,
        "sample_rate_hz": fs,
        "burst_true_offset": offset,
        "burst_detected_start": res.triage.profile.burst_start if res.triage.profile else -1,
        "burst_detected_end": res.triage.profile.burst_end if res.triage.profile else -1,
        "triage_latency_ms": res.triage.triage_latency_ms,
        "total_cpu_elapsed_s": round(elapsed_s, 3),
        "meets_30s_nfr": elapsed_s < 30.0,
        "meets_10s_triage": res.triage.triage_latency_ms <= 10_000.0,
        "status": res.status,
        "crc_passed": res.frame_validation.crc_passed,
        "recovered_payload": res.frame_validation.payload_ascii,
    }
    out = ROOT / "outputs" / "cpu_1msps_perf.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
