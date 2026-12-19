"""NFR: 1-second capture at 1 MS/s analysed in under 30 s on laptop CPU."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_cli.analyze import run_full_pipeline
from phase2.mentor_demo.r2_benchmark import generate_framed_capture


def main() -> int:
    payload = b"ASTRA123"
    fs = 1_000_000.0
    t0 = time.perf_counter()
    iq, meta = generate_framed_capture(
        "QPSK", 20.0, payload, np.random.default_rng(20261220),
        n_samples=int(fs), sps=20, fs=fs,
    )
    gen_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    result = run_full_pipeline(
        iq_data=iq, sample_rate=fs, source_name="perf_1msps_qpsk",
        top_k=5, device="cpu", fast_triage=True, max_downstream_seconds=25.0,
    )
    analysis_s = time.perf_counter() - t1
    total_s = time.perf_counter() - t0
    val = result.get("stages", {}).get("validation", {})
    print(f"Capture: 1.0 s @ 1 MS/s ({len(iq):,} complex samples; generation {gen_s:.2f}s)")
    print(f"Analysis wall time: {analysis_s:.2f}s (total incl. generation {total_s:.2f}s)")
    print(f"Verdict: {val.get('crc_status')} | final={result.get('final')}")
    print("TARGET < 30.0 s:", "PASS" if analysis_s < 30.0 else "FAIL")
    return 0 if analysis_s < 30.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
