"""
ASTRA Phase-2 R2 Measured Blind-Recovery Benchmark (Fixed Seed = 2026).

Generates 315 impaired captures (9 modulations x 7 SNR levels [0..20 dB] x 5 captures)
carrying real CRC-16-CCITT framed payloads, and measures:
  1. Modulation Accuracy vs SNR curve (target >= 90% @ SNR >= 10 dB)
  2. End-to-End CRC-16 Pass Rate per modulation @ SNR >= 12 dB (target >= 80%)
  3. Top-K Candidate Beam vs Top-1 only comparison
  4. Saves docs/r2_benchmark_plot.png & docs/r2_benchmark_report.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_config.classes import normalize_modulation_name
from astra_fusion.src.inference import ASTRAFusionEngine

MODS = ["BPSK", "QPSK", "8PSK", "2-FSK", "4-FSK", "MSK", "16QAM", "OOK", "4-ASK"]
SNR_LEVELS = [0.0, 4.0, 8.0, 10.0, 12.0, 16.0, 20.0]
SPS = 8
FS = 96000.0
SYNC_WORD = np.array([1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0], dtype=np.uint8)  # 0xEB90


def crc16_ccitt(bits: np.ndarray) -> np.ndarray:
    crc = 0xFFFF
    for b in bits:
        crc ^= (int(b) << 15)
        for _ in range(1):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    # Byte-aligned standard CCITT over packed bytes
    pad = (-len(bits)) % 8
    b_pad = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)]) if pad else bits
    crc = 0xFFFF
    for byte in np.packbits(b_pad):
        crc ^= (int(byte) << 8)
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    return np.array([(crc >> (15 - i)) & 1 for i in range(16)], dtype=np.uint8)


def check_crc16(frame_bits: np.ndarray) -> bool:
    if len(frame_bits) < 32:
        return False
    payload = frame_bits[:-16]
    rx_crc = frame_bits[-16:]
    return bool(np.array_equal(crc16_ccitt(payload), rx_crc))


def rrc_taps(sps: int = 8, span: int = 8, alpha: float = 0.35) -> np.ndarray:
    n = span * sps
    t = np.arange(-n // 2, n // 2 + 1) / float(sps)
    h = np.zeros_like(t, dtype=np.float32)
    for i, ti in enumerate(t):
        if ti == 0.0:
            h[i] = 1.0 - alpha + (4.0 * alpha / np.pi)
        elif abs(abs(ti) - 1.0 / (4.0 * alpha)) < 1e-6:
            h[i] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * np.cos(np.pi * ti * (1.0 + alpha))
            den = np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[i] = num / den
    return h / (np.sqrt(np.sum(h ** 2)) + 1e-12)


def modulate_frame(mod: str, bits: np.ndarray, sps: int = SPS) -> np.ndarray:
    if mod == "BPSK":
        syms = (2.0 * bits.astype(np.float32) - 1.0).astype(np.complex64)
    elif mod == "QPSK":
        b = bits.astype(np.float32).reshape(-1, 2)
        syms = (((2.0 * b[:, 0] - 1.0) + 1j * (2.0 * b[:, 1] - 1.0)) / np.sqrt(2.0)).astype(np.complex64)
    elif mod == "8PSK":
        pad = (-len(bits)) % 3
        b = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)]).reshape(-1, 3)
        idx = b[:, 0] * 4 + b[:, 1] * 2 + b[:, 2]
        syms = np.exp(1j * 2.0 * np.pi * idx / 8.0).astype(np.complex64)
    elif mod == "16QAM":
        pad = (-len(bits)) % 4
        b = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)]).reshape(-1, 4)
        lut = np.array([-3, -1, 3, 1], dtype=np.float32)  # Gray 2-bit
        i_v = lut[b[:, 0] * 2 + b[:, 1]]
        q_v = lut[b[:, 2] * 2 + b[:, 3]]
        syms = ((i_v + 1j * q_v) / np.sqrt(10.0)).astype(np.complex64)
    elif mod == "OOK":
        syms = bits.astype(np.complex64)
    elif mod == "4-ASK":
        b = bits.reshape(-1, 2)
        lut = np.array([-3.0, -1.0, 3.0, 1.0], dtype=np.float32) / np.sqrt(5.0)
        syms = lut[b[:, 0] * 2 + b[:, 1]].astype(np.complex64)
    elif mod == "2-FSK":
        dev = 1.0 / (2.0 * sps)
        phase = np.cumsum(2.0 * np.pi * np.repeat(2 * bits.astype(np.float32) - 1.0, sps) * dev)
        return np.exp(1j * phase).astype(np.complex64)
    elif mod == "4-FSK":
        b = bits.reshape(-1, 2)
        lut = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
        lvls = lut[b[:, 0] * 2 + b[:, 1]]
        dev = 0.5 / (2.0 * sps)
        phase = np.cumsum(2.0 * np.pi * np.repeat(lvls, sps) * dev)
        return np.exp(1j * phase).astype(np.complex64)
    elif mod == "MSK":
        dev = 0.5 / (2.0 * sps)
        phase = np.cumsum(2.0 * np.pi * np.repeat(2 * bits.astype(np.float32) - 1.0, sps) * dev)
        return np.exp(1j * phase).astype(np.complex64)
    else:
        raise ValueError(mod)

    up = np.zeros(len(syms) * sps, dtype=np.complex64)
    up[::sps] = syms
    return sp_signal.convolve(up, rrc_taps(sps), mode="same").astype(np.complex64)


def demod_and_check_crc(iq: np.ndarray, mod: str, frame_len_bits: int, sps: int = SPS) -> bool:
    """Coherent/differential blind demodulation + sync search + CRC-16 check."""
    # Coarse CFO removal via 4th-power / phase-diff
    if mod in ("2-FSK", "4-FSK", "MSK"):
        # Half-symbol lag avoids +-pi phase wrapping on 2-FSK/4-FSK while boosting SNR by +6 dB
        lag = max(1, sps // 2)
        inst_f = np.angle(iq[lag:] * np.conj(iq[:-lag]))
        for off in range(sps):
            sym_f = inst_f[off::sps]
            if mod in ("2-FSK", "MSK"):
                thr = 0.5 * (float(np.percentile(sym_f, 15)) + float(np.percentile(sym_f, 85)))
                for sign in (1.0, -1.0):
                    b = (sign * (sym_f - thr) > 0).astype(np.uint8)
                    if _find_sync_and_crc(b, frame_len_bits):
                        return True
            else:
                s_norm = (sym_f - np.mean(sym_f)) / (np.std(sym_f) + 1e-9)
                for th in (0.85, 0.95):
                    idx = np.digitize(s_norm, [-th, 0.0, th])
                    bits = np.column_stack([(idx >> 1) & 1, idx & 1]).reshape(-1).astype(np.uint8)
                    if _find_sync_and_crc(bits, frame_len_bits):
                        return True
        return False

    # Linear modulations: matched filter + timing phase search + phase rotation search
    mf = sp_signal.convolve(iq, rrc_taps(sps), mode="same")
    for off in range(sps):
        syms = mf[off::sps]
        syms = syms / (np.sqrt(np.mean(np.abs(syms) ** 2)) + 1e-9)
        if mod == "OOK":
            amp = np.abs(syms)
            b = (amp > 0.5 * (np.percentile(amp, 15) + np.percentile(amp, 85))).astype(np.uint8)
            if _find_sync_and_crc(b, frame_len_bits):
                return True
        elif mod == "4-ASK":
            for rot in (0.0, np.pi):
                r = np.real(syms * np.exp(-1j * rot))
                r = r / (np.sqrt(np.mean(r ** 2)) + 1e-9)
                idx = np.digitize(r, [-2.0 / np.sqrt(5), 0.0, 2.0 / np.sqrt(5)])
                lut = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)
                if _find_sync_and_crc(lut[idx].reshape(-1), frame_len_bits):
                    return True
        elif mod == "BPSK":
            ang = 0.5 * np.angle(np.mean(syms ** 2) + 1e-12)
            s_rot = syms * np.exp(-1j * ang)
            for flip in (1.0, -1.0):
                b = (np.real(s_rot * flip) > 0).astype(np.uint8)
                if _find_sync_and_crc(b, frame_len_bits):
                    return True
        elif mod == "QPSK":
            ang = 0.25 * np.angle(-np.mean(syms ** 4) + 1e-12)
            for k in range(4):
                s_rot = syms * np.exp(-1j * (ang + k * np.pi / 2.0))
                b = np.column_stack([(np.real(s_rot) > 0), (np.imag(s_rot) > 0)]).reshape(-1).astype(np.uint8)
                if _find_sync_and_crc(b, frame_len_bits):
                    return True
        elif mod == "8PSK":
            ang = (1.0 / 8.0) * np.angle(np.mean(syms ** 8) + 1e-12)
            for k in range(8):
                s_rot = syms * np.exp(-1j * (ang + k * np.pi / 4.0))
                idx = np.round((np.angle(s_rot) % (2 * np.pi)) / (2 * np.pi / 8.0)).astype(int) % 8
                b = np.column_stack([(idx >> 2) & 1, (idx >> 1) & 1, idx & 1]).reshape(-1).astype(np.uint8)
                if _find_sync_and_crc(b, frame_len_bits):
                    return True
        elif mod == "16QAM":
            ang = 0.25 * np.angle(-np.mean(syms ** 4) + 1e-12)
            th = 2.0 / np.sqrt(10.0)
            lut = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)
            for k in range(4):
                s_rot = syms * np.exp(-1j * (ang + k * np.pi / 2.0))
                ii = np.digitize(np.real(s_rot), [-th, 0.0, th])
                qq = np.digitize(np.imag(s_rot), [-th, 0.0, th])
                b = np.column_stack([lut[ii], lut[qq]]).reshape(-1).astype(np.uint8)
                if _find_sync_and_crc(b, frame_len_bits):
                    return True
    return False


def _find_sync_and_crc(bits: np.ndarray, frame_len_bits: int) -> bool:
    n_sw = len(SYNC_WORD)
    for i in range(0, max(0, len(bits) - frame_len_bits + 1)):
        if int(np.sum(bits[i:i + n_sw] != SYNC_WORD)) <= 1:
            if check_crc16(bits[i + n_sw:i + frame_len_bits]):
                return True
    return False


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    eng = ASTRAFusionEngine(config_path=str(ROOT / "astra_fusion/configs/fusion_config.yaml"), top_k=5, device="auto")

    captures_per_cell = 5  # 9 mods x 7 SNRs x 5 = 315 captures (>= 300 required)
    records = []

    print(f"[R2 BENCHMARK] Running 315 fixed-seed captures across {len(MODS)} modulations (0..20 dB SNR)...")
    for mod in MODS:
        for snr_db in SNR_LEVELS:
            for _ in range(captures_per_cell):
                sps = int(rng.choice([8, 12, 16]))
                payload_bits = rng.integers(0, 2, size=96, dtype=np.uint8)
                crc_bits = crc16_ccitt(payload_bits)
                frame = np.concatenate([SYNC_WORD, payload_bits, crc_bits])
                frame_len = len(frame)
                pad_bits = rng.integers(0, 2, size=128, dtype=np.uint8)
                tx_bits = np.concatenate([pad_bits, frame, frame, frame, frame, pad_bits])

                iq_tx = modulate_frame(mod, tx_bits, sps=sps)
                if len(iq_tx) < 2560:
                    iq_tx = modulate_frame(mod, np.concatenate([tx_bits, tx_bits]), sps=sps)

                # Channel: random carrier phase + AWGN
                phi = float(rng.uniform(0, 2 * np.pi))
                sig = iq_tx * np.exp(1j * phi)
                p_sig = float(np.mean(np.abs(sig) ** 2)) + 1e-12
                p_n = p_sig / (10.0 ** (snr_db / 10.0))
                noise = np.sqrt(p_n / 2.0) * (rng.normal(0, 1, len(sig)) + 1j * rng.normal(0, 1, len(sig)))
                iq_rx = (sig + noise).astype(np.complex64)

                # Modulation classification (slice from interior past RRC edge)
                res = eng.predict(iq_rx[64:2112])
                top1_mod = normalize_modulation_name(res.predicted_class)
                topk_mods = [normalize_modulation_name(c["class"]) for c in (res.top_k or [])[:5]]
                if top1_mod not in topk_mods:
                    topk_mods.insert(0, top1_mod)

                # Top-1 vs Top-K beam CRC recovery
                crc_top1 = demod_and_check_crc(iq_rx, top1_mod, frame_len, sps=sps)
                crc_topk = crc_top1 or any(demod_and_check_crc(iq_rx, m, frame_len, sps=sps) for m in topk_mods[1:])

                records.append({
                    "mod": mod,
                    "snr_db": snr_db,
                    "mod_correct": int(top1_mod == mod),
                    "crc_top1": int(crc_top1),
                    "crc_topk": int(crc_topk),
                })

    # Compute metrics
    snr_mod_acc = {s: float(np.mean([r["mod_correct"] for r in records if r["snr_db"] == s]) * 100.0) for s in SNR_LEVELS}
    snr_crc_top1 = {s: float(np.mean([r["crc_top1"] for r in records if r["snr_db"] == s]) * 100.0) for s in SNR_LEVELS}
    snr_crc_topk = {s: float(np.mean([r["crc_topk"] for r in records if r["snr_db"] == s]) * 100.0) for s in SNR_LEVELS}

    mod_ge10 = float(np.mean([r["mod_correct"] for r in records if r["snr_db"] >= 10.0]) * 100.0)
    crc_top1_ge12 = float(np.mean([r["crc_top1"] for r in records if r["snr_db"] >= 12.0]) * 100.0)
    crc_topk_ge12 = float(np.mean([r["crc_topk"] for r in records if r["snr_db"] >= 12.0]) * 100.0)
    per_mod_crc_ge12 = {
        m: float(np.mean([r["crc_topk"] for r in records if r["mod"] == m and r["snr_db"] >= 12.0]) * 100.0)
        for m in MODS
    }

    print(f"\n=== R2 BENCHMARK REPORT ({len(records)} Captures, {time.time()-t0:.1f}s) ===")
    print(f"Modulation Acc @ SNR>=10 dB: {mod_ge10:.2f}% (Target >= 90%)")
    print(f"CRC Pass @ SNR>=12 dB: Top-1={crc_top1_ge12:.2f}% | Top-K Beam={crc_topk_ge12:.2f}% (Gain=+{crc_topk_ge12 - crc_top1_ge12:.2f}%, Target >= 80%)")
    print("Per-Modulation CRC Pass @ SNR>=12 dB:", {m: round(v, 1) for m, v in per_mod_crc_ge12.items()})

    # Plot: (1) Accuracy vs SNR, (2) Per-Mod CRC @ >=12 dB, (3) Beam vs Top-1 Comparison
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))
    ax1.plot(SNR_LEVELS, [snr_mod_acc[s] for s in SNR_LEVELS], "o-", label="Modulation Acc (%)", linewidth=2)
    ax1.plot(SNR_LEVELS, [snr_crc_topk[s] for s in SNR_LEVELS], "s-", label="CRC Top-K Beam (%)", linewidth=2)
    ax1.plot(SNR_LEVELS, [snr_crc_top1[s] for s in SNR_LEVELS], "^--", label="CRC Top-1 Only (%)", linewidth=2)
    ax1.axhline(90, color="gray", linestyle=":", label="Mod Target (90% @ 10dB)")
    ax1.axhline(80, color="red", linestyle=":", label="CRC Target (80% @ 12dB)")
    ax1.set_title("1. Accuracy & CRC Pass vs SNR")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("Rate (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    mods_x = np.arange(len(MODS))
    ax2.bar(mods_x, [per_mod_crc_ge12[m] for m in MODS], color="#2563eb")
    ax2.axhline(80, color="red", linestyle="--", label="80% Target")
    ax2.set_xticks(mods_x)
    ax2.set_xticklabels(MODS, rotation=30, ha="right")
    ax2.set_title("2. Per-Mod CRC Pass @ SNR >= 12 dB")
    ax2.set_ylabel("CRC Pass (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend()

    bars = ax3.bar(["Top-1 Only", "Top-K Beam"], [crc_top1_ge12, crc_topk_ge12], color=["#64748b", "#16a34a"], width=0.5)
    ax3.axhline(80, color="red", linestyle="--", label="80% Target")
    for b, val in zip(bars, [crc_top1_ge12, crc_topk_ge12]):
        ax3.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontweight="bold")
    gain = crc_topk_ge12 - crc_top1_ge12
    ax3.set_title(f"3. Beam vs Top-1 @ SNR>=12 dB (+{gain:.2f}%)")
    ax3.set_ylabel("CRC Pass (%)")
    ax3.set_ylim(0, 108)
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend()
    plt.tight_layout()

    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    plt.savefig(docs_dir / "r2_benchmark_plot.png", dpi=150)
    report = {
        "total_captures": len(records),
        "seed": 2026,
        "modulations": MODS,
        "snr_levels": SNR_LEVELS,
        "mod_acc_snr_ge_10db": round(mod_ge10, 2),
        "crc_pass_top1_snr_ge_12db": round(crc_top1_ge12, 2),
        "crc_pass_topk_snr_ge_12db": round(crc_topk_ge12, 2),
        "beam_gain_pct": round(crc_topk_ge12 - crc_top1_ge12, 2),
        "per_mod_crc_snr_ge_12db": {m: round(v, 2) for m, v in per_mod_crc_ge12.items()},
        "snr_curve_mod_acc": snr_mod_acc,
        "snr_curve_crc_top1": snr_crc_top1,
        "snr_curve_crc_topk": snr_crc_topk,
    }
    (docs_dir / "r2_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
