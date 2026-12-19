"""
ASTRA Phase-2 R2: 3-Component Independent Blind Framed CRC-16 Benchmark.

Component A — Generator: Encodes real [SYNC(32b)][LEN(8b)][PAYLOAD][CRC-16-CCITT(16b)]
  frames across 8 dynamically selected modulations x 6 SNRs (0..20 dB) with fixed seed.
Component B — Blind Inference: Calls UnifiedRecoveryPipeline.analyze(iq, fs, top_k=1/3)
  with ZERO ground-truth access.
Component C — Independent Evaluator: Computes real CRC-16 pass rate, exact payload match,
  Mod Top-1/Top-3, Baud Top-1, Top-3 vs Top-1 gain, Noise FPR, latency P50/P95, JSON/CSV/PNG.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List
import numpy as np
from scipy.signal import upfirdn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_synthetic.modulation import root_raised_cosine_filter
from phase2.modulation_registry import ModulationCapabilityRegistry
from phase2.receiver import UnifiedRecoveryPipeline, build_crc16_frame_bits

SEED = 20261219
FS = 192000.0
SPS = 8
BAUD = FS / SPS  # 24,000 Bd
SNR_LEVELS = [0, 5, 10, 12, 15, 20]
TARGET_MODS = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "2-FSK", "4-FSK", "MSK"]


def _modulate_bits_rrc(mod: str, bits: np.ndarray, sps: int = SPS) -> np.ndarray:
    b = bits.astype(np.float64)
    if mod == "BPSK":
        syms = (1.0 - 2.0 * b).astype(np.complex128)
    elif mod == "QPSK":
        p = b[: (len(b) // 2) * 2].reshape(-1, 2)
        syms = ((1.0 - 2.0 * p[:, 0]) + 1j * (1.0 - 2.0 * p[:, 1])) / np.sqrt(2.0)
    elif mod == "8PSK":
        p = b[: (len(b) // 3) * 3].reshape(-1, 3)
        idx = (p[:, 0] * 4 + p[:, 1] * 2 + p[:, 2]).astype(int)
        # Gray mapping matching astra_demodulation
        ang = np.array([0, 1, 3, 2, 7, 6, 4, 5])[idx] * (2 * np.pi / 8.0)
        syms = np.exp(1j * ang)
    elif mod == "16QAM":
        p = b[: (len(b) // 4) * 4].reshape(-1, 4)
        lvl = np.array([-3.0, -1.0, 3.0, 1.0])
        i_v = lvl[(p[:, 0] * 2 + p[:, 1]).astype(int)]
        q_v = lvl[(p[:, 2] * 2 + p[:, 3]).astype(int)]
        syms = (i_v + 1j * q_v) / np.sqrt(10.0)
    elif mod == "64QAM":
        p = b[: (len(b) // 6) * 6].reshape(-1, 6)
        lvl = np.array([-7, -5, -1, -3, 7, 5, 1, 3], dtype=np.float64)
        i_v = lvl[(p[:, 0] * 4 + p[:, 1] * 2 + p[:, 2]).astype(int)]
        q_v = lvl[(p[:, 3] * 4 + p[:, 4] * 2 + p[:, 5]).astype(int)]
        syms = (i_v + 1j * q_v) / np.sqrt(42.0)
    elif mod in {"2-FSK", "4-FSK", "MSK"}:
        if mod == "4-FSK":
            p = b[: (len(b) // 2) * 2].reshape(-1, 2)
            sym_idx = (p[:, 0] * 2 + p[:, 1])
            freq_norm = (sym_idx - 1.5) * 0.5  # dev normalized
            f_inst = np.repeat(freq_norm, sps) * (2.0 * np.pi / sps)
        elif mod == "MSK":
            f_inst = np.repeat(1.0 - 2.0 * b, sps) * (np.pi / (2.0 * sps))
        else:
            f_inst = np.repeat(1.0 - 2.0 * b, sps) * (np.pi / sps)
        return np.exp(1j * np.cumsum(f_inst)).astype(np.complex64)
    else:
        raise ValueError(f"Unsupported generator mod: {mod}")

    taps = root_raised_cosine_filter(beta=0.35, span_symbols=8, sps=sps)
    return upfirdn(taps, syms, up=sps).astype(np.complex64)


def _generate_framed_capture(mod: str, snr_db: float, seed: int) -> tuple[np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(48, 122, size=10, dtype=np.uint8).tolist())
    frame = build_crc16_frame_bits(payload)
    pad = rng.integers(0, 2, size=48, dtype=np.uint8)
    bits = np.concatenate([pad, frame, pad, frame, pad, frame, pad]).astype(np.uint8)
    iq = _modulate_bits_rrc(mod, bits, sps=SPS)
    cfo_hz = float(rng.uniform(-250.0, 250.0))
    phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    t = np.arange(len(iq), dtype=np.float64) / FS
    iq = (iq * np.exp(1j * (2.0 * np.pi * cfo_hz * t + phase0))).astype(np.complex64)
    sp = float(np.mean(np.abs(iq) ** 2)) + 1e-12
    npw = sp / (10.0 ** (snr_db / 10.0))
    iq = iq + (np.sqrt(npw / 2.0) * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))).astype(np.complex64)
    iq = iq - np.mean(iq)
    iq = iq / (np.sqrt(np.mean(np.abs(iq) ** 2)) + 1e-12)
    return iq, {"modulation": mod, "symbol_rate_hz": BAUD, "snr_db": snr_db, "cfo_hz": cfo_hz, "payload_bytes": payload}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-cell", type=int, default=7, help="8 * 6 * 7 = 336 signal captures")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = ROOT / "outputs" / "r2_full_recovery"
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = ModulationCapabilityRegistry()
    eligible = [m.canonical_name for m in reg.list_eligible(min_level=5, require_synthetic=True) if m.canonical_name in TARGET_MODS]

    pipe = UnifiedRecoveryPipeline(device=args.device, top_k=3)
    pipe.warmup()

    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    by_snr = defaultdict(lambda: {"n": 0, "mod_t1": 0, "mod_tk": 0, "crc_t1": 0, "crc_tk": 0, "pay_t1": 0, "pay_tk": 0})
    by_mod_12 = defaultdict(lambda: {"n": 0, "mod_t1": 0, "crc_t1": 0, "crc_tk": 0, "pay_tk": 0})
    lats: List[float] = []
    done = 0
    total = len(eligible) * len(SNR_LEVELS) * args.per_cell

    for mod in eligible:
        for snr_db in SNR_LEVELS:
            for j in range(args.per_cell):
                done += 1
                iq, gt = _generate_framed_capture(mod, float(snr_db), SEED + done)
                # Strict zero-oracle Top-1 and Top-3 blind runs on identical capture
                r1 = pipe.analyze(iq, FS, analysis_id=f"c{done:04d}_k1", source_id=f"anon_{done:04d}", top_k=1)
                r3 = pipe.analyze(iq, FS, analysis_id=f"c{done:04d}_k3", source_id=f"anon_{done:04d}", top_k=3)
                lats.append(r3.total_latency_ms)

                top_mods = [c["class"] for c in r3.triage.top_k_modulations]
                m_t1 = (top_mods[0] == gt["modulation"]) if top_mods else False
                m_tk = gt["modulation"] in top_mods
                c1 = bool(r1.frame_validation.crc_passed)
                c3 = bool(r3.frame_validation.crc_passed)
                p1 = c1 and (r1.frame_validation.payload_bytes == gt["payload_bytes"])
                p3 = c3 and (r3.frame_validation.payload_bytes == gt["payload_bytes"])

                srec = by_snr[snr_db]
                srec["n"] += 1
                srec["mod_t1"] += int(m_t1)
                srec["mod_tk"] += int(m_tk)
                srec["crc_t1"] += int(c1)
                srec["crc_tk"] += int(c3)
                srec["pay_t1"] += int(p1)
                srec["pay_tk"] += int(p3)

                if snr_db >= 12:
                    mrec = by_mod_12[mod]
                    mrec["n"] += 1
                    mrec["mod_t1"] += int(m_t1)
                    mrec["crc_t1"] += int(c1)
                    mrec["crc_tk"] += int(c3)
                    mrec["pay_tk"] += int(p3)

                rows.append({
                    "id": f"anon_{done:04d}",
                    "mod_gt": mod,
                    "snr_db": snr_db,
                    "mod_pred_t1": top_mods[0] if top_mods else "UNKNOWN",
                    "crc_t1": int(c1),
                    "crc_t3": int(c3),
                    "exact_pay_t3": int(p3),
                    "latency_ms": round(r3.total_latency_ms, 1),
                })
                if done % 48 == 0 or done == total:
                    print(f"  [{done}/{total}] elapsed={time.perf_counter() - t0:.1f}s")

    # Negative / OOD noise (24 captures)
    noise_fp = 0
    for k in range(24):
        nr = np.random.default_rng(SEED + 9000 + k)
        n_iq = (nr.standard_normal(8192) + 1j * nr.standard_normal(8192)).astype(np.complex64)
        res_n = pipe.analyze(n_iq, FS, analysis_id=f"noise_{k}", source_id=f"noise_{k}", top_k=1)
        if res_n.status != "UNKNOWN":
            noise_fp += 1

    # Save CSV
    csv_path = out_dir / "r2_full_recovery_rows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "seed": SEED,
        "signal_captures": total,
        "noise_ood_captures": 24,
        "noise_fpr_pct": round(noise_fp / 24 * 100.0, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 1),
        "by_snr": {
            str(s): {k: (round(v / max(1, by_snr[s]["n"]) * 100.0, 2) if k != "n" else v) for k, v in by_snr[s].items()}
            for s in SNR_LEVELS
        },
        "by_mod_snr_ge_12": {
            m: {k: (round(v / max(1, by_mod_12[m]["n"]) * 100.0, 2) if k != "n" else v) for k, v in by_mod_12[m].items()}
            for m in eligible
        },
    }
    json_path = out_dir / "r2_full_recovery_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot CRC-16 Pass vs SNR
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=140)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#111b2e")
    ax.plot(SNR_LEVELS, [summary["by_snr"][str(s)]["mod_t1"] for s in SNR_LEVELS], "o-", color="#38bdf8", label="Mod Top-1")
    ax.plot(SNR_LEVELS, [summary["by_snr"][str(s)]["crc_t1"] for s in SNR_LEVELS], "^--", color="#94a3b8", label="Real CRC-16 Pass (Top-1)")
    ax.plot(SNR_LEVELS, [summary["by_snr"][str(s)]["crc_tk"] for s in SNR_LEVELS], "s-", color="#00e5a0", label="Real CRC-16 Pass (Top-3 Beam)")
    ax.axhline(90, ls="--", color="#f59e0b", lw=1.2, label="Mod Target 90%")
    ax.axhline(80, ls="--", color="#ef4444", lw=1.2, label="CRC Target 80%")
    ax.set_ylim(0, 105)
    ax.set_xlabel("SNR (dB)", color="#cbd5e1")
    ax.set_ylabel("Rate (%)", color="#cbd5e1")
    ax.set_title("ASTRA Blind Framed CRC-16 Recovery vs. SNR (336 Captures)", color="#f8fafc", fontweight="bold")
    ax.grid(True, alpha=0.22, color="#64748b")
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "r2_full_crc16_vs_snr.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
