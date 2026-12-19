#!/usr/bin/env python
"""CLI runner for the ASTRA Mentor Demo R2 blind recovery benchmark.

Usage:
  python scripts/run_mentor_r2_benchmark.py --mode quick      # diagnostic only (not official evidence)
  python scripts/run_mentor_r2_benchmark.py --mode official   # >=300 captures, full artifact set
  python scripts/run_mentor_r2_benchmark.py --mode official --device cuda

Artifacts:
  official -> outputs/mentor_demo/r2_benchmark_official.json (+ CSV/PNG/dataset/evidence)
  quick    -> outputs/mentor_demo/r2_benchmark_quick.json + outputs/mentor_demo/quick/
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase2.mentor_demo.r2_benchmark import (  # noqa: E402
    OFFICIAL_PER_CELL,
    QUICK_OOD,
    QUICK_PER_CELL,
    QUICK_SNR_LEVELS,
    R2Config,
    TOP_K_BEAM,
    run_r2_benchmark,
)


def _print_progress(ev: dict) -> None:
    if ev.get("event") in ("start", "phase", "done"):
        msg = ev.get("message", "")
        if msg:
            print(f"[R2 {ev.get('phase', '')}] {msg}", flush=True)
    elif ev.get("event") == "progress":
        eta = ev.get("eta_s")
        eta_s = f"{eta:.0f}s" if isinstance(eta, (int, float)) else "?"
        print(
            f"[R2] {ev.get('completed')}/{ev.get('total')} | mod={ev.get('current_modulation')} snr={ev.get('current_snr_db')} "
            f"| elapsed={ev.get('elapsed_s')}s eta={eta_s} | failed={ev.get('failed')}",
            flush=True,
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ASTRA Mentor Demo R2 blind benchmark")
    ap.add_argument("--mode", choices=["official", "quick"], default="official")
    ap.add_argument("--device", default=None, help="cuda|cpu (default auto)")
    ap.add_argument("--out-dir", default=None, help="override output root (official dataset dir remains canonical unless changed in code)")
    ap.add_argument("--per-cell", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--no-save-captures", action="store_true", help="do not persist .npy captures (not recommended for official)")
    ap.add_argument("--cancel-after", type=float, default=None, help="debug: cancel after N seconds")
    args = ap.parse_args(argv)

    if args.mode == "quick":
        cfg = R2Config(mode="quick", snr_levels=list(QUICK_SNR_LEVELS), per_cell=args.per_cell or QUICK_PER_CELL,
                       n_ood=QUICK_OOD, top_k_beam=args.top_k or TOP_K_BEAM, save_captures=not args.no_save_captures)
    else:
        cfg = R2Config(mode="official", per_cell=args.per_cell or OFFICIAL_PER_CELL,
                       top_k_beam=args.top_k or TOP_K_BEAM, save_captures=not args.no_save_captures)
    if args.device:
        cfg.device = args.device
    cancel_event = threading.Event() if args.cancel_after else None
    if cancel_event is not None:
        threading.Timer(args.cancel_after, cancel_event.set).start()

    art = run_r2_benchmark(mode=args.mode, progress_callback=_print_progress, cancel_event=cancel_event,
                           device=args.device, out_dir=args.out_dir, config=cfg)
    if art.get("state") == "CANCELLED":
        print("R2 benchmark cancelled; official artifacts were not overwritten.")
        return 130
    print("\n===== R2 SUMMARY =====")
    print(json.dumps(art.get("summary", {}), indent=2))
    print(f"\nArtifact: {art.get('artifacts', {}).get('json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
