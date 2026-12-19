"""
ASTRA Phase-2 R1 Live TLS KiwiSDR (wss://) Narrowband Channelizer & Triage.

Captures live complex I/Q over wss://, isolates the strongest narrowband HF carrier
via FFT peak detection, frequency-shifts to baseband, low-pass filters & decimates
to match CNN/XGBoost SPS (4-24), and runs ASTRAFusionEngine + XGBoostSymbolRateRanker.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import websockets
from scipy import signal as sp_signal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_fusion.src.inference import ASTRAFusionEngine
from astra_symbol_rate.src.dataset_builder import build_candidate_dataset_from_signals
from astra_symbol_rate.src.xgboost_ranker import XGBoostSymbolRateRanker

FS_KIWI = 12000.0


async def capture_kiwi_iq(host: str, freq_khz: float, seconds: float = 5.5, max_samples: int = 65536) -> np.ndarray:
    ts = int(time.time())
    uri = f"wss://{host}/kiwi/{ts}/SND"
    samples: List[complex] = []
    async with websockets.connect(uri, open_timeout=10, close_timeout=2) as ws:
        await ws.send("SET auth t=kiwi p=#")
        await ws.send("SET ident_user=astra")
        t_end = time.time() + seconds
        ready = False
        while time.time() < t_end and len(samples) < max_samples:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
            except asyncio.TimeoutError:
                break
            if isinstance(msg, bytes):
                if not ready and msg.startswith(b"MSG aud"):
                    await ws.send("SET AR OK in=12000 out=12000")
                    await ws.send("SET compression=0")
                    await ws.send(f"SET mod=iq low_cut=-6000 high_cut=6000 freq={freq_khz:.2f}")
                    await ws.send("SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50")
                    await ws.send("SET keepalive")
                    ready = True
                elif msg.startswith(b"SND"):
                    hdr_len = 20 if (len(msg) - 20) % 4 == 0 else 10
                    pcm = np.frombuffer(msg[hdr_len:], dtype=">i2")
                    if len(pcm) >= 2 and len(pcm) % 2 == 0:
                        iq = pcm[0::2].astype(np.float32) + 1j * pcm[1::2].astype(np.float32)
                        samples.extend(iq)
    return np.array(samples[:max_samples], dtype=np.complex64)


def isolate_narrowband_carrier(
    iq: np.ndarray,
    fs: float = FS_KIWI,
    bw_hz: float = 400.0,
    decim: int = 16,
) -> Tuple[np.ndarray, float, float, float]:
    """Finds strongest active carrier in PSD, shifts to 0 Hz, LPFs, and decimates."""
    iq = iq - np.mean(iq)
    freqs, psd = sp_signal.welch(iq, fs=fs, nperseg=min(2048, len(iq)), return_onesided=False)
    freqs = np.fft.fftshift(freqs)
    psd = np.fft.fftshift(psd)

    # Ignore DC bin (+/- 40 Hz) to avoid LO leakage
    valid = np.abs(freqs) > 40.0
    noise_floor = float(np.median(psd[valid])) + 1e-12
    peak_idx = int(np.argmax(np.where(valid, psd, 0.0)))
    f_peak = float(freqs[peak_idx])
    snr_est_db = float(10.0 * np.log10((psd[peak_idx] + 1e-12) / noise_floor))

    # Mix peak to 0 Hz baseband
    n = np.arange(len(iq), dtype=np.float64)
    bb = iq * np.exp(-1j * 2.0 * np.pi * (f_peak / fs) * n).astype(np.complex64)

    # Narrowband Butterworth low-pass + decimate
    cutoff = min(0.45, (bw_hz / 2.0) / (fs / 2.0))
    sos = sp_signal.butter(5, cutoff, btype="low", output="sos")
    bb_filt = sp_signal.sosfiltfilt(sos, bb).astype(np.complex64)
    iq_dec = bb_filt[::decim]
    fs_eff = fs / decim
    return iq_dec, f_peak, snr_est_db, fs_eff


async def run_live_broadcaster_check(hosts: Optional[List[str]] = None) -> None:
    hosts = hosts or ["hasenberg01.kiwisdr.ch", "hasenberg02.kiwisdr.ch", "altstetten01.kiwisdr.ch", "hasenberg03.kiwisdr.ch"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eng = ASTRAFusionEngine(config_path=str(ROOT / "astra_fusion/configs/fusion_config.yaml"), device=device)
    xgb_r = XGBoostSymbolRateRanker()
    xgb_r.load(str(ROOT / "checkpoints/symbol_rate_ranker.joblib"))

    bands: List[Tuple[str, float, float, int]] = [
        ("VLF Beacon (161.98 kHz)", 161.9767, 300.0, 16),
        ("40m Dig (7068.19 kHz)", 7068.1896, 300.0, 16),
        ("80m Dig-1 (3575.29 kHz)", 3575.2908, 250.0, 24),
        ("80m Dig-2 (3575.87 kHz)", 3575.8708, 250.0, 24),
        ("80m Dig-3 (3574.71 kHz)", 3574.7108, 250.0, 24),
    ]

    print(f"\n[ASTRA LIVE KIWISDR] Candidate Hosts: {hosts}")
    print("=" * 84)
    for idx, (label, freq_khz, bw_hz, decim) in enumerate(bands):
        t0 = time.time()
        iq_raw = np.array([], dtype=np.complex64)
        used_host = hosts[0]
        for h in hosts:
            try:
                iq_raw = await capture_kiwi_iq(h, freq_khz, seconds=5.5, max_samples=65536)
                if len(iq_raw) >= 4096:
                    used_host = h
                    break
            except Exception:
                continue
        if len(iq_raw) < 4096:
            print(f"{label:<24} | All hosts busy/unreachable ({len(iq_raw)} samples)")
            continue

        iq_nb, f_peak, snr_db, fs_eff = isolate_narrowband_carrier(iq_raw, fs=FS_KIWI, bw_hz=bw_hz, decim=decim)
        if len(iq_nb) < 2048:
            iq_nb = np.pad(iq_nb, (0, 2048 - len(iq_nb)))
        win = iq_nb[:2048]
        res = eng.predict(win)
        top3 = [(c["class"], round(c["probability"], 3)) for c in (res.top_k or [])[:3]]

        ds = build_candidate_dataset_from_signals(
            [(iq_nb[:min(4096, len(iq_nb))], {"signal_id": f"kiwi_{idx}", "sample_rate_hz": fs_eff})],
            tolerance_percent=3.0,
        )
        sr_str = "n/a"
        if len(ds["X"]) > 0:
            p = xgb_r.predict_proba(ds["X"])
            sr_str = f"p={p.max():.3f} ({len(p)} cands)"

        dt = time.time() - t0
        print(
            f"{label:<24} | Peak={f_peak:+6.1f}Hz SNR~{snr_db:4.1f}dB | "
            f"Top1={res.predicted_class:<7} ({res.confidence:.2f}) | Top3={top3} | XGB={sr_str} | {dt:.1f}s"
        )
    print("=" * 84)


if __name__ == "__main__":
    asyncio.run(run_live_broadcaster_check())
