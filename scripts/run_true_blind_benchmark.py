"""
ASTRA Phase 1: True Blind End-to-End Benchmark Runner.

Strict Zero-Oracle Contract:
  - Only the raw IQ capture and legitimate acquisition metadata (sample_rate_hz)
    are passed into run_full_pipeline().
  - Ground-truth labels (modulation, baud, FEC, interleaver, payload) are NEVER
    passed into any inference, sync, demod, or validation stage.
  - Ground truth is compared strictly AFTER pipeline completion.

Evaluates:
  1. full_verification_suite (70 .wav captures across 14 waveforms)
  2. datasets/ASTRA_FINAL_TEST_SET (1,000 signals + 50 negative/noise captures)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_cli.analyze import load_iq_file, run_full_pipeline
from astra_config.classes import normalize_modulation_name


def _baud_match(est: float, gt: float, tol: float = 0.05) -> bool:
    if gt <= 0 or est <= 0:
        return False
    return abs(est - gt) / gt <= tol


def evaluate_full_verification_suite(
    top_k: int = 3,
    device: str = "cpu",
    max_captures: Optional[int] = None,
) -> Dict[str, Any]:
    suite_dir = ROOT / "full_verification_suite"
    gt_csv = suite_dir / "ground_truth.csv"
    rows = list(csv.DictReader(gt_csv.open("r", encoding="utf-8")))
    if max_captures is not None:
        rows = rows[:max_captures]

    n = len(rows)
    mod_top1 = 0
    mod_topk = 0
    baud_top1 = 0
    baud_topk = 0
    sync_locked = 0
    val_passed = 0
    latencies: List[float] = []
    per_mod: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "top1": 0, "topk": 0, "baud_top1": 0, "sync": 0})

    for idx, row in enumerate(rows, 1):
        wav_path = suite_dir / row["filename_wav"]
        iq, fs = load_iq_file(wav_path)  # sample_rate read from WAV header (legitimate metadata)

        t0 = time.perf_counter()
        res = run_full_pipeline(iq_data=iq, sample_rate=fs, source_name=wav_path.name, top_k=top_k, device=device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        # Post-inference comparison against ground truth ONLY
        gt_mod = normalize_modulation_name(row["true_modulation"])
        gt_baud = float(row["true_symbol_rate_bd"])

        s = res.get("stages", {})
        mod_s = s.get("modulation", {})
        pred_mod = normalize_modulation_name(mod_s.get("predicted_class", "UNKNOWN"))
        topk_mods = [normalize_modulation_name(c.get("class", "")) for c in mod_s.get("top_candidates", [])]

        sr_s = s.get("symbol_rate", {})
        pred_baud = float(sr_s.get("estimated_baud", 0.0))
        topk_bauds = [float(c.get("symbol_rate_hz", 0.0)) for c in sr_s.get("top_candidates", [])]

        is_m1 = pred_mod == gt_mod
        is_mk = gt_mod in topk_mods
        is_b1 = _baud_match(pred_baud, gt_baud)
        is_bk = any(_baud_match(b, gt_baud) for b in topk_bauds)
        is_sync = bool(s.get("synchronization", {}).get("locked", False))
        is_val = bool(s.get("validation", {}).get("passed", False))

        mod_top1 += int(is_m1)
        mod_topk += int(is_mk)
        baud_top1 += int(is_b1)
        baud_topk += int(is_bk)
        sync_locked += int(is_sync)
        val_passed += int(is_val)

        pm = per_mod[gt_mod]
        pm["n"] += 1
        pm["top1"] += int(is_m1)
        pm["topk"] += int(is_mk)
        pm["baud_top1"] += int(is_b1)
        pm["sync"] += int(is_sync)

        if idx % 10 == 0 or idx == n:
            print(f"  [full_verification_suite {idx}/{n}] mod_top1={mod_top1}/{idx} ({mod_top1/idx*100:.1f}%)")

    return {
        "dataset": "full_verification_suite",
        "total_captures": n,
        "mod_top1_pct": round(mod_top1 / max(1, n) * 100.0, 2),
        "mod_topk_pct": round(mod_topk / max(1, n) * 100.0, 2),
        "baud_top1_pct": round(baud_top1 / max(1, n) * 100.0, 2),
        "baud_topk_pct": round(baud_topk / max(1, n) * 100.0, 2),
        "blind_sync_lock_pct": round(sync_locked / max(1, n) * 100.0, 2),
        "validation_pass_pct": round(val_passed / max(1, n) * 100.0, 2),
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
        "per_modulation": dict(per_mod),
    }


def _eval_final_item(task: Tuple[str, Dict[str, Any], int, str]) -> Dict[str, Any]:
    sig_id, rec, top_k, device = task
    ds_dir = ROOT / "datasets" / "ASTRA_FINAL_TEST_SET"
    cap_path = Path(rec["file_path"])
    if not cap_path.is_file():
        cap_path = ds_dir / "captures" / rec["filename"]

    # Legitimate acquisition metadata ONLY (sample_rate_hz)
    fs = float(rec["sample_rate_hz"])
    iq, _ = load_iq_file(cap_path, sample_rate_hint=fs)

    t0 = time.perf_counter()
    res = run_full_pipeline(iq_data=iq, sample_rate=fs, source_name=sig_id, top_k=top_k, device=device)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    s = res.get("stages", {})
    mod_s = s.get("modulation", {})
    pred_mod = normalize_modulation_name(mod_s.get("predicted_class", "UNKNOWN"))
    topk_mods = [normalize_modulation_name(c.get("class", "")) for c in mod_s.get("top_candidates", [])]

    if bool(rec.get("is_noise", False)):
        return {
            "is_noise": True,
            "lat_ms": lat_ms,
            "noise_fp": pred_mod != "UNKNOWN" and res.get("summary", {}).get("overall_status") != "UNKNOWN",
        }

    gt_mod = normalize_modulation_name(rec["modulation"])
    gt_baud = float(rec["symbol_rate_hz"])
    gt_int = str(rec.get("interleaver_family", "none")).lower()
    gt_fec = str(rec.get("fec_family", "none")).lower()
    gt_payload_bits = rec.get("payload_bits", [])

    sr_s = s.get("symbol_rate", {})
    pred_baud = float(sr_s.get("estimated_baud", 0.0))
    topk_bauds = [float(c.get("symbol_rate_hz", 0.0)) for c in sr_s.get("top_candidates", [])]

    pred_int = str(s.get("interleaver", {}).get("type", "none")).lower()
    int_coded = gt_int not in {"none", "identity", ""}
    pred_fec = str(s.get("fec", {}).get("code", "none")).lower()
    fec_coded = gt_fec not in {"none", "uncoded", ""}

    p_hex = res.get("summary", {}).get("payload_hex", "")
    exact = False
    if gt_payload_bits and p_hex:
        gt_bytes = np.packbits(np.asarray(gt_payload_bits, dtype=np.uint8)).tobytes()
        if gt_bytes and gt_bytes.hex() in p_hex:
            exact = True

    return {
        "is_noise": False,
        "lat_ms": lat_ms,
        "mod_top1": pred_mod == gt_mod,
        "mod_topk": gt_mod in topk_mods,
        "baud_top1": _baud_match(pred_baud, gt_baud),
        "baud_topk": any(_baud_match(b, gt_baud) for b in topk_bauds),
        "sync_locked": bool(s.get("synchronization", {}).get("locked", False)),
        "val_passed": bool(s.get("validation", {}).get("passed", False)),
        "int_coded": int_coded,
        "int_match": int_coded and (gt_int in pred_int or pred_int in gt_int),
        "fec_coded": fec_coded,
        "fec_match": fec_coded and (gt_fec in pred_fec or pred_fec in gt_fec),
        "exact_payload": exact,
    }


def evaluate_final_test_set(
    top_k: int = 3,
    device: str = "cpu",
    max_captures: Optional[int] = None,
    workers: int = 1,
) -> Dict[str, Any]:
    ds_dir = ROOT / "datasets" / "ASTRA_FINAL_TEST_SET"
    gt_data: Dict[str, Any] = json.loads((ds_dir / "ground_truth.json").read_text(encoding="utf-8"))
    items = list(gt_data.items())
    if max_captures is not None:
        items = items[:max_captures]

    sig_total = 0
    noise_total = 0
    noise_fp = 0

    mod_top1 = 0
    mod_topk = 0
    baud_top1 = 0
    baud_topk = 0
    sync_locked = 0
    int_non_none_total = 0
    int_non_none_match = 0
    fec_non_none_total = 0
    fec_non_none_match = 0
    val_passed = 0
    exact_payload = 0
    latencies: List[float] = []

    tasks = [(sig_id, rec, top_k, device) for sig_id, rec in items]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results_iter = ex.map(_eval_final_item, tasks, chunksize=4)
            for idx, r in enumerate(results_iter, 1):
                latencies.append(r["lat_ms"])
                if r["is_noise"]:
                    noise_total += 1
                    if r["noise_fp"]:
                        noise_fp += 1
                else:
                    sig_total += 1
                    mod_top1 += int(r["mod_top1"])
                    mod_topk += int(r["mod_topk"])
                    baud_top1 += int(r["baud_top1"])
                    baud_topk += int(r["baud_topk"])
                    sync_locked += int(r["sync_locked"])
                    val_passed += int(r["val_passed"])
                    if r["int_coded"]:
                        int_non_none_total += 1
                        int_non_none_match += int(r["int_match"])
                    if r["fec_coded"]:
                        fec_non_none_total += 1
                        fec_non_none_match += int(r["fec_match"])
                    exact_payload += int(r["exact_payload"])
                if idx % 50 == 0 or idx == len(items):
                    print(f"  [ASTRA_FINAL_TEST_SET {idx}/{len(items)}] sig={sig_total} mod_top1={mod_top1} noise_fp={noise_fp}/{noise_total}")
    else:
        for idx, task in enumerate(tasks, 1):
            r = _eval_final_item(task)
            latencies.append(r["lat_ms"])
            if r["is_noise"]:
                noise_total += 1
                if r["noise_fp"]:
                    noise_fp += 1
            else:
                sig_total += 1
                mod_top1 += int(r["mod_top1"])
                mod_topk += int(r["mod_topk"])
                baud_top1 += int(r["baud_top1"])
                baud_topk += int(r["baud_topk"])
                sync_locked += int(r["sync_locked"])
                val_passed += int(r["val_passed"])
                if r["int_coded"]:
                    int_non_none_total += 1
                    int_non_none_match += int(r["int_match"])
                if r["fec_coded"]:
                    fec_non_none_total += 1
                    fec_non_none_match += int(r["fec_match"])
                exact_payload += int(r["exact_payload"])
            if idx % 50 == 0 or idx == len(items):
                print(f"  [ASTRA_FINAL_TEST_SET {idx}/{len(items)}] sig={sig_total} mod_top1={mod_top1} noise_fp={noise_fp}/{noise_total}")

    return {
        "dataset": "ASTRA_FINAL_TEST_SET",
        "total_evaluated": len(items),
        "signal_captures": sig_total,
        "noise_ood_captures": noise_total,
        "noise_false_positive_rate_pct": round(noise_fp / max(1, noise_total) * 100.0, 2),
        "mod_top1_pct": round(mod_top1 / max(1, sig_total) * 100.0, 2),
        "mod_topk_pct": round(mod_topk / max(1, sig_total) * 100.0, 2),
        "baud_top1_pct": round(baud_top1 / max(1, sig_total) * 100.0, 2),
        "baud_topk_pct": round(baud_topk / max(1, sig_total) * 100.0, 2),
        "blind_sync_lock_pct": round(sync_locked / max(1, sig_total) * 100.0, 2),
        "interleaver_coded_match_pct": round(int_non_none_match / max(1, int_non_none_total) * 100.0, 2),
        "fec_coded_match_pct": round(fec_non_none_match / max(1, fec_non_none_total) * 100.0, 2),
        "validation_pass_pct": round(val_passed / max(1, sig_total) * 100.0, 2),
        "exact_payload_recovery_pct": round(exact_payload / max(1, sig_total) * 100.0, 2),
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ASTRA True Blind End-to-End Benchmark (Zero Oracle)")
    parser.add_argument("--suite", choices=["all", "verification", "final"], default="all")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-captures", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"[TrueBlindBenchmark] device={args.device}, top_k={args.top_k}, suite={args.suite}, workers={args.workers}")
    report: Dict[str, Any] = {"device": args.device, "top_k": args.top_k, "suites": {}}

    if args.suite in {"all", "verification"}:
        print("\n--- Evaluating full_verification_suite (70 captures) ---")
        report["suites"]["full_verification_suite"] = evaluate_full_verification_suite(
            top_k=args.top_k, device=args.device, max_captures=args.max_captures
        )

    if args.suite in {"all", "final"}:
        print("\n--- Evaluating ASTRA_FINAL_TEST_SET (1,050 captures) ---")
        report["suites"]["ASTRA_FINAL_TEST_SET"] = evaluate_final_test_set(
            top_k=args.top_k, device=args.device, max_captures=args.max_captures, workers=args.workers
        )

    out_path = ROOT / "checkpoints" / "true_blind_benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
