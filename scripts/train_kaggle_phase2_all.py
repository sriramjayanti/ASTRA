"""
ASTRA Phase-2 Kaggle Dual-GPU Hybrid 16-Class CNN Training & Calibration Script.

Hybrid 16-Class Dataset (~80k-128k windows):
  Canonical Classes (16, matching models/model_manifest.json):
    2-FSK, 4-FSK, BPSK, QPSK, 8PSK, 16PSK, DQPSK, MSK,
    16QAM, 32QAM, 64QAM, 256QAM, 4-ASK, 8-ASK, OOK, UNKNOWN
  Sources:
    1. Real CSPB.ML.2018R2 (all 28 batches): bpsk, qpsk, 8psk, dqpsk, msk, 16qam, 64qam, 256qam
    2. Physics-based synthetic top-up to --samples-per-class (default 6000 -> ~96,000 windows)
       with hard OTA impairments:
         - SNR [-4, +24] dB (weighted toward [0, 12] dB)
         - Random CFO (up to +-0.1 * Fs / +-5 kHz), random carrier phase
         - Fractional SPS & timing offset
         - 2-3 tap multipath fading, mild IQ imbalance, DC offset, clipping
         - UNKNOWN: AWGN, CW tone(s), swept chirps, broadband filtered noise, narrowband interference
  Models:
    1. ResNet1DV2 (1D Raw IQ Waveform CNN, [2, 2048])
    2. SpectrogramCNN2DV2 (2D STFT Spectrogram CNN, [1, 128, 128])
    3. Calibrated Late Fusion (w_1d, w_2d, T_1d, T_2d) + R2 >=90% @ >=10 dB check

Features:
  - In-memory Hybrid generator + .npz cache (astra_rf_dataset_hybrid16.npz)
  - Strict group-stratified 70/15/15 split by signal_id (zero leakage)
  - Auto-loads existing checkpoints from repo / /kaggle/input for fine-tuning
  - Dual-GPU nn.DataParallel + PyTorch AMP (fp16) + num_workers=0 + tqdm tables
  - Bundles best weights into /kaggle/working/astra_phase2_checkpoints.zip
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from scipy import optimize as sp_optimize
from scipy import signal as sp_signal
from tqdm.auto import tqdm

# Ensure repo is available in Kaggle
REPO_URL = "https://github.com/sriramjayanti/ASTRA.git"
if not (Path("astra_modulation_v2").exists() and Path("astra_config").exists()):
    if not Path("ASTRA").exists():
        os.system(f"git clone --depth 1 {REPO_URL}")
    os.chdir("ASTRA")

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_config.classes import MODULATION_CLASSES_V2
from astra_modulation_v2.class_schema import CLASS_SCHEMA_VERSION, NUM_CLASSES_V2
from astra_modulation_v2.dataset_builder import IQPreprocessorV2, iq_to_tensor_1d, iq_to_spectrogram_2d
from astra_modulation_v2.models.resnet1d import ResNet1DV2
from astra_modulation_v2.models.spectrogram_cnn import SpectrogramCNN2DV2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count() if DEVICE.type == "cuda" else 0
print(f"[ASTRA KAGGLE TRAIN] Device: {DEVICE} | GPUs: {NUM_GPUS} | PyTorch: {torch.__version__}")

# Canonical 16 classes (exact order matching models/model_manifest.json)
FULL_16_CLASSES = [
    "2-FSK", "4-FSK", "BPSK", "QPSK", "8PSK", "16PSK", "DQPSK", "MSK",
    "16QAM", "32QAM", "64QAM", "256QAM", "4-ASK", "8-ASK", "OOK", "UNKNOWN",
]
LOCKED_CLASSES = [
    "BPSK", "QPSK", "8PSK", "2-FSK", "4-FSK", "MSK", "16QAM", "OOK", "4-ASK", "UNKNOWN",
]
ACTIVE_CLASSES = list(FULL_16_CLASSES)
CLASS_NAME_TO_ID = {c: i for i, c in enumerate(MODULATION_CLASSES_V2)}

CSPB_METADATA_URL = "https://cyclostationary.blog/wp-content/uploads/2023/09/signal_record_C_2023.txt"
CSPB_BATCH_URL_TEMPLATE = "https://cyclostationary.blog/wp-content/uploads/2023/09/CSPB.ML_.2018R2_{batch_idx}.zip"
CSPB_MOD_MAP = {
    "bpsk": "BPSK",
    "qpsk": "QPSK",
    "8psk": "8PSK",
    "dqpsk": "DQPSK",
    "msk": "MSK",
    "16qam": "16QAM",
    "64qam": "64QAM",
    "256qam": "256QAM",
}
CSPB_FS_HZ = 192000.0

OUT_DIR = Path("/kaggle/working/astra_checkpoints") if Path("/kaggle/working").exists() else (ROOT / "checkpoints_kaggle")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_CACHE = (Path("/kaggle/working") if Path("/kaggle/working").exists() else ROOT) / "astra_rf_dataset_hybrid16.npz"


def rrc_taps(sps: int, span: int = 8, alpha: float = 0.35) -> np.ndarray:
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


# 32-QAM cross constellation (6x6 grid excluding the 4 corners), unit average power
_QAM32_POINTS = np.array(
    [i + 1j * q for i in (-5, -3, -1, 1, 3, 5) for q in (-5, -3, -1, 1, 3, 5) if not (abs(i) == 5 and abs(q) == 5)],
    dtype=np.complex64,
)
_QAM32_POINTS /= np.sqrt(np.mean(np.abs(_QAM32_POINTS) ** 2))


def sample_weighted_snr(rng: np.random.Generator) -> float:
    """SNR in [-4, +24] dB with heavier sampling in [0, 12] dB for hard high-order classes."""
    u = float(rng.random())
    if u < 0.15:
        return float(rng.uniform(-4.0, 0.0))
    if u < 0.70:
        return float(rng.uniform(0.0, 12.0))
    return float(rng.uniform(12.0, 24.0))


def _apply_fractional_resample(sig: np.ndarray, frac_offset: float, rng: np.random.Generator) -> np.ndarray:
    """Applies small fractional timing shift and optional mild resampling jitter."""
    n = len(sig)
    # Linear/cubic fractional delay via interp on real/imag
    t_orig = np.arange(n, dtype=np.float64)
    rate_jitter = float(rng.uniform(0.985, 1.015)) if rng.random() < 0.35 else 1.0
    t_new = (t_orig - (n / 2.0)) * rate_jitter + (n / 2.0) + frac_offset
    t_new = np.clip(t_new, 0.0, n - 1.0001)
    re = np.interp(t_new, t_orig, np.real(sig))
    im = np.interp(t_new, t_orig, np.imag(sig))
    return (re + 1j * im).astype(np.complex64)


def _synth_unknown(total_len: int, rng: np.random.Generator) -> np.ndarray:
    """Generates one of 5 UNKNOWN / non-target signal types."""
    kind = int(rng.integers(0, 5))
    t = np.arange(total_len, dtype=np.float64)
    if kind == 0:
        # Pure AWGN
        return (rng.normal(0, 1, total_len) + 1j * rng.normal(0, 1, total_len)).astype(np.complex64) / np.sqrt(2.0)
    if kind == 1:
        # Unmodulated CW tone(s) (1 or 2 tones)
        n_tones = int(rng.choice([1, 2]))
        sig = np.zeros(total_len, dtype=np.complex64)
        for _ in range(n_tones):
            f0 = float(rng.uniform(-0.40, 0.40))
            phi = float(rng.uniform(0, 2 * np.pi))
            sig += (np.exp(1j * (2.0 * np.pi * f0 * t + phi)) / n_tones).astype(np.complex64)
        return sig
    if kind == 2:
        # Swept linear / quadratic chirp
        t_ch = np.linspace(-1.0, 1.0, total_len)
        k = float(rng.uniform(5.0, 35.0))
        f0 = float(rng.uniform(-0.20, 0.20))
        return np.exp(1j * (np.pi * k * (t_ch ** 2) + 2.0 * np.pi * f0 * t)).astype(np.complex64)
    if kind == 3:
        # Broadband band-limited colored noise
        w = (rng.normal(0, 1, total_len) + 1j * rng.normal(0, 1, total_len)).astype(np.complex64)
        cutoff = float(rng.uniform(0.15, 0.70))
        taps = sp_signal.firwin(31, cutoff)
        return sp_signal.lfilter(taps, [1.0], w).astype(np.complex64)
    # Narrowband interference / pulsed tone burst over low-level noise
    bg = 0.2 * (rng.normal(0, 1, total_len) + 1j * rng.normal(0, 1, total_len)).astype(np.complex64)
    f_int = float(rng.uniform(-0.35, 0.35))
    env = np.zeros(total_len, dtype=np.float32)
    b_start = int(rng.integers(0, max(1, total_len // 2)))
    b_len = int(rng.integers(total_len // 6, max(total_len // 6 + 1, total_len - b_start)))
    env[b_start:b_start + b_len] = 1.0
    tone = env * np.exp(1j * (2.0 * np.pi * f_int * t + float(rng.uniform(0, 2 * np.pi))))
    return (bg + tone).astype(np.complex64)


def synth_iq_window(mod_name: str, rng: np.random.Generator, n_samples: int = 2048) -> Tuple[np.ndarray, float]:
    """Generates a balanced, fractional-SPS, hard-impaired complex IQ window for all 16 classes."""
    sps = int(rng.choice([4, 6, 8, 10, 12, 16, 20, 24]))
    fs = float(rng.choice([96000.0, 192000.0, 200000.0, 384000.0]))
    alpha = float(rng.uniform(0.20, 0.45))
    snr_db = sample_weighted_snr(rng)
    n_syms = math.ceil(n_samples / sps) + 40
    total_len = n_syms * sps

    if mod_name == "BPSK":
        syms = rng.choice([-1.0, 1.0], size=n_syms).astype(np.complex64)
    elif mod_name == "QPSK":
        pts = np.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=np.complex64) / np.sqrt(2.0)
        syms = rng.choice(pts, size=n_syms)
    elif mod_name == "8PSK":
        pts = np.exp(1j * 2.0 * np.pi * np.arange(8) / 8.0).astype(np.complex64)
        syms = rng.choice(pts, size=n_syms)
    elif mod_name == "16PSK":
        pts = np.exp(1j * 2.0 * np.pi * np.arange(16) / 16.0).astype(np.complex64)
        syms = rng.choice(pts, size=n_syms)
    elif mod_name == "DQPSK":
        # Differential pi/4-DQPSK
        dphi = rng.choice(np.array([-3, -1, 1, 3], dtype=np.float32) * (np.pi / 4.0), size=n_syms)
        phi = np.cumsum(dphi) + float(rng.uniform(0, 2 * np.pi))
        syms = np.exp(1j * phi).astype(np.complex64)
    elif mod_name == "16QAM":
        g = np.array([-3, -1, 1, 3], dtype=np.float32)
        syms = ((rng.choice(g, n_syms) + 1j * rng.choice(g, n_syms)) / np.sqrt(10.0)).astype(np.complex64)
    elif mod_name == "32QAM":
        syms = rng.choice(_QAM32_POINTS, size=n_syms).astype(np.complex64)
    elif mod_name == "64QAM":
        g = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32)
        syms = ((rng.choice(g, n_syms) + 1j * rng.choice(g, n_syms)) / np.sqrt(42.0)).astype(np.complex64)
    elif mod_name == "256QAM":
        g = np.arange(-15, 16, 2, dtype=np.float32)
        syms = ((rng.choice(g, n_syms) + 1j * rng.choice(g, n_syms)) / np.sqrt(170.0)).astype(np.complex64)
    elif mod_name == "OOK":
        syms = rng.choice([0.0, 1.0], size=n_syms).astype(np.complex64)
    elif mod_name == "4-ASK":
        pts = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.complex64) / np.sqrt(5.0)
        syms = rng.choice(pts, size=n_syms)
    elif mod_name == "8-ASK":
        pts = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=np.complex64) / np.sqrt(21.0)
        syms = rng.choice(pts, size=n_syms)
    elif mod_name == "2-FSK":
        bits = rng.choice([-1.0, 1.0], size=n_syms)
        h_idx = float(rng.choice([0.75, 1.0, 1.25, 1.5]))
        dev = h_idx / (2.0 * sps)
        phase = np.cumsum(2.0 * np.pi * np.repeat(bits, sps) * dev) + rng.uniform(0, 2 * np.pi)
        raw = np.exp(1j * phase).astype(np.complex64)
    elif mod_name == "4-FSK":
        lvls = rng.choice([-3.0, -1.0, 1.0, 3.0], size=n_syms)
        dev = float(rng.choice([0.35, 0.5, 0.7])) / (2.0 * sps)
        phase = np.cumsum(2.0 * np.pi * np.repeat(lvls, sps) * dev) + rng.uniform(0, 2 * np.pi)
        raw = np.exp(1j * phase).astype(np.complex64)
    elif mod_name == "MSK":
        bits = rng.choice([-1.0, 1.0], size=n_syms)
        dev = 0.5 / (2.0 * sps)
        phase = np.cumsum(2.0 * np.pi * np.repeat(bits, sps) * dev) + rng.uniform(0, 2 * np.pi)
        raw = np.exp(1j * phase).astype(np.complex64)
    else:  # UNKNOWN
        raw = _synth_unknown(total_len, rng)

    if mod_name not in ("2-FSK", "4-FSK", "MSK", "UNKNOWN"):
        up = np.zeros(total_len, dtype=np.complex64)
        up[::sps] = syms
        raw = sp_signal.convolve(up, rrc_taps(sps, 8, alpha), mode="same").astype(np.complex64)

    # Fractional SPS & timing offset
    start = int(rng.integers(sps * 2, max(sps * 2 + 1, len(raw) - n_samples - sps * 2)))
    sig = raw[start:start + n_samples].copy()
    frac_off = float(rng.uniform(-0.5 * sps, 0.5 * sps))
    sig = _apply_fractional_resample(sig, frac_off, rng)

    # 2-3 tap multipath fading (55% prob)
    if mod_name != "UNKNOWN" and rng.random() < 0.55:
        n_taps = int(rng.choice([2, 3]))
        out = sig.copy()
        for tap_idx in range(1, n_taps):
            tau = int(rng.integers(1 + (tap_idx - 1) * 2, 4 + tap_idx * 2))
            if tau >= n_samples:
                continue
            amp = float(rng.uniform(0.05, 0.25 if tap_idx == 1 else 0.14))
            g_tap = amp * np.exp(1j * float(rng.uniform(0, 2 * np.pi)))
            out[tau:] = out[tau:] + g_tap * sig[:-tau]
        sig = out.astype(np.complex64)

    # Random CFO: mix of small realistic (+-5 kHz / +-0.025*Fs) and wide (+-0.1*Fs)
    if rng.random() < 0.70:
        cfo_hz = float(rng.uniform(-5000.0, 5000.0))
        cfo_norm = cfo_hz / fs
    else:
        cfo_norm = float(rng.uniform(-0.10, 0.10))
    phi0 = float(rng.uniform(0, 2 * np.pi))
    sig = (sig * np.exp(1j * (2.0 * np.pi * cfo_norm * np.arange(n_samples) + phi0))).astype(np.complex64)

    # Mild IQ imbalance + DC offset
    g_imb = float(rng.uniform(-0.05, 0.05))
    p_imb = float(rng.uniform(-0.05, 0.05))
    i_c = np.real(sig) * (1.0 + g_imb)
    q_c = np.imag(sig) * (1.0 - g_imb) + np.real(sig) * np.sin(p_imb)
    sig = (i_c + 1j * q_c).astype(np.complex64)
    if rng.random() < 0.50:
        rms = float(np.sqrt(np.mean(np.abs(sig) ** 2))) + 1e-12
        dc = (float(rng.uniform(-0.03, 0.03)) + 1j * float(rng.uniform(-0.03, 0.03))) * rms
        sig = (sig + dc).astype(np.complex64)

    # Soft/hard clipping (25% prob)
    if rng.random() < 0.25:
        rms = float(np.sqrt(np.mean(np.abs(sig) ** 2))) + 1e-12
        clip_lvl = float(rng.uniform(2.0, 3.5)) * rms
        re_c = np.clip(np.real(sig), -clip_lvl, clip_lvl)
        im_c = np.clip(np.imag(sig), -clip_lvl, clip_lvl)
        sig = (re_c + 1j * im_c).astype(np.complex64)

    # AWGN
    if mod_name != "UNKNOWN":
        p_sig = float(np.mean(np.abs(sig) ** 2)) + 1e-12
        p_noise = p_sig / (10.0 ** (snr_db / 10.0))
        noise = np.sqrt(p_noise / 2.0) * (rng.normal(0, 1, n_samples) + 1j * rng.normal(0, 1, n_samples))
        sig = (sig + noise).astype(np.complex64)

    return sig, snr_db


def _download_with_ua(url: str, dest: Path, desc: str = "") -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        with tqdm(total=total or None, unit="B", unit_scale=True, desc=desc, leave=False, dynamic_ncols=True) as pbar:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                pbar.update(len(chunk))


def _discover_local_cspb(cspb_dir: Optional[str] = None) -> Tuple[Optional[Path], List[Path], List[Path]]:
    """Finds local CSPB metadata, batch zips, and/or extracted .tim files without downloading."""
    search_roots: List[Path] = []
    if cspb_dir:
        search_roots.append(Path(cspb_dir))
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        search_roots.append(kaggle_input)

    meta_file: Optional[Path] = None
    zip_files: List[Path] = []
    tim_files: List[Path] = []

    for root in search_roots:
        if not root.exists():
            continue
        if meta_file is None:
            meta_hits = sorted(root.rglob("signal_record_C_2023.txt"))
            if meta_hits:
                meta_file = meta_hits[0]
        if not zip_files:
            zip_files = sorted(root.rglob("CSPB.ML_.2018R2_*.zip"))
        if not tim_files and not zip_files:
            tim_files = sorted(root.rglob("*.tim"))
        if meta_file and (zip_files or tim_files):
            break

    return meta_file, zip_files, tim_files


def _parse_cspb_raw_tim(
    raw: bytes,
    stem: str,
    meta_map: Dict[int, Tuple[str, float]],
    collected: Dict[str, List[Tuple[np.ndarray, float, str]]],
    max_per_class: int,
    max_windows_per_file: int,
    n_samples: int,
) -> None:
    m = re.search(r"(\d+)", stem)
    if not m:
        return
    sig_id = int(m.group(1))
    if sig_id not in meta_map:
        return
    mod_name, snr_db = meta_map[sig_id]
    if len(collected[mod_name]) >= max_per_class:
        return
    if len(raw) <= 8 + n_samples * 8:
        return
    arr = np.frombuffer(raw[8:], dtype=np.float32)
    iq_full = (arr[0::2] + 1j * arr[1::2]).astype(np.complex64)
    max_wins = min(max_windows_per_file, len(iq_full) // n_samples)
    for w_i in range(max_wins):
        if len(collected[mod_name]) >= max_per_class:
            break
        s = w_i * n_samples
        win = iq_full[s:s + n_samples].copy()
        if np.isfinite(win).all() and np.mean(np.abs(win) ** 2) > 1e-12:
            collected[mod_name].append((win, snr_db, f"cspb_{sig_id}"))


def load_cspb28_real_windows(
    max_per_class: int = 2500,
    max_windows_per_file: int = 2,
    n_samples: int = 2048,
    seed: int = 42,
    cspb_dir: Optional[str] = None,
) -> Dict[str, List[Tuple[np.ndarray, float, str]]]:
    """Loads all 28 CSPB.ML.2018R2 batches into per-class real IQ windows.

    Checks --cspb-dir and /kaggle/input/ first (zero download; never deletes local files).
    Falls back to streaming from cyclostationary.blog (deletes each temp zip immediately).
    Returns mapping: mod_name -> list of (iq_complex64[n_samples], snr_db, group_id).
    """
    rng = np.random.default_rng(seed)
    collected: Dict[str, List[Tuple[np.ndarray, float, str]]] = defaultdict(list)
    local_meta, local_zips, local_tims = _discover_local_cspb(cspb_dir)

    with tempfile.TemporaryDirectory(prefix="astra_cspb_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        if local_meta is not None:
            meta_path = local_meta
            print(f"\n[CSPB.ML.2018R2] Using local metadata: {meta_path}")
        else:
            meta_path = tmp_path / "signal_record_C_2023.txt"
            print("\n[CSPB.ML.2018R2] Downloading metadata record...")
            _download_with_ua(CSPB_METADATA_URL, meta_path, desc="CSPB metadata")

        meta_map: Dict[int, Tuple[str, float]] = {}
        for line in meta_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            try:
                sig_id = int(parts[0].strip())
            except ValueError:
                continue
            raw_mod = parts[1].strip().lower()
            if raw_mod not in CSPB_MOD_MAP:
                continue
            try:
                snr_db = float(parts[7])
            except ValueError:
                snr_db = 10.0
            meta_map[sig_id] = (CSPB_MOD_MAP[raw_mod], snr_db)
        print(f"   Indexed {len(meta_map):,} CSPB records across {sorted(set(m for m, _ in meta_map.values()))}")

        if local_zips:
            print(f"   [Local Mode] Reading {len(local_zips)} attached CSPB zip batch(es) (zero download)...")
            for zp in tqdm(local_zips, desc="Local CSPB zips", unit="batch", dynamic_ncols=True):
                if all(len(collected[m]) >= max_per_class for m in CSPB_MOD_MAP.values()):
                    break
                try:
                    with zipfile.ZipFile(zp, "r") as zf:
                        tim_names = [n for n in zf.namelist() if n.lower().endswith(".tim")]
                        rng.shuffle(tim_names)
                        for name in tim_names:
                            _parse_cspb_raw_tim(
                                zf.read(name), Path(name).stem, meta_map,
                                collected, max_per_class, max_windows_per_file, n_samples,
                            )
                except Exception as exc:
                    print(f"   [WARN] Skipping local zip {zp.name}: {exc}")
        elif local_tims:
            print(f"   [Local Mode] Reading {len(local_tims):,} extracted .tim files (zero download)...")
            rng.shuffle(local_tims)
            for tp in tqdm(local_tims, desc="Local CSPB .tim", unit="file", dynamic_ncols=True):
                if all(len(collected[m]) >= max_per_class for m in CSPB_MOD_MAP.values()):
                    break
                try:
                    _parse_cspb_raw_tim(
                        tp.read_bytes(), tp.stem, meta_map,
                        collected, max_per_class, max_windows_per_file, n_samples,
                    )
                except Exception as exc:
                    print(f"   [WARN] Skipping local file {tp.name}: {exc}")
        else:
            zip_path = tmp_path / "cspb_batch.zip"
            for batch_idx in tqdm(range(1, 29), desc="CSPB.ML.2018R2 batches", unit="batch", dynamic_ncols=True):
                if all(len(collected[m]) >= max_per_class for m in CSPB_MOD_MAP.values()):
                    break
                url = CSPB_BATCH_URL_TEMPLATE.format(batch_idx=batch_idx)
                try:
                    _download_with_ua(url, zip_path, desc=f"Batch {batch_idx:02d}/28")
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        tim_names = [n for n in zf.namelist() if n.lower().endswith(".tim")]
                        rng.shuffle(tim_names)
                        for name in tim_names:
                            _parse_cspb_raw_tim(
                                zf.read(name), Path(name).stem, meta_map,
                                collected, max_per_class, max_windows_per_file, n_samples,
                            )
                except Exception as exc:
                    print(f"   [WARN] Skipping CSPB batch {batch_idx}: {exc}")
                finally:
                    if zip_path.exists():
                        zip_path.unlink()

    counts = {m: len(collected[m]) for m in sorted(CSPB_MOD_MAP.values())}
    print(f"   Collected {sum(counts.values()):,} real CSPB windows: {counts}")
    return collected


def _group_stratified_split(
    y: np.ndarray,
    groups: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 20261226,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict zero-leakage group-stratified 70/15/15 split by signal_id."""
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for cls_id in np.unique(y):
        cls_mask = (y == cls_id)
        cls_indices = np.where(cls_mask)[0]
        grp_to_idxs: Dict[str, List[int]] = defaultdict(list)
        for idx in cls_indices:
            grp_to_idxs[str(groups[idx])].append(int(idx))
        gids = sorted(grp_to_idxs.keys())
        rng.shuffle(gids)
        n_g = len(gids)
        n_tr = int(round(n_g * train_ratio))
        n_va = int(round(n_g * val_ratio))
        for g in gids[:n_tr]:
            tr_idx.extend(grp_to_idxs[g])
        for g in gids[n_tr:n_tr + n_va]:
            va_idx.extend(grp_to_idxs[g])
        for g in gids[n_tr + n_va:]:
            te_idx.extend(grp_to_idxs[g])
    return np.array(tr_idx, dtype=np.int64), np.array(va_idx, dtype=np.int64), np.array(te_idx, dtype=np.int64)


_HANN_CACHE: Dict[str, torch.Tensor] = {}


def _batch_iq_to_spec2d(
    bx_1d: torch.Tensor,
    n_fft: int = 128,
    hop_length: int = 32,
    win_length: int = 128,
    target_f: int = 128,
    target_t: int = 128,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Batched GPU STFT matching astra_modulation_v2.dataset_builder.iq_to_spectrogram_2d."""
    dev_key = str(bx_1d.device)
    win = _HANN_CACHE.get(dev_key)
    if win is None or win.device != bx_1d.device:
        win = torch.hann_window(win_length, device=bx_1d.device, dtype=torch.float32)
        _HANN_CACHE[dev_key] = win
    iq_c = torch.complex(bx_1d[:, 0].float(), bx_1d[:, 1].float())
    stft = torch.stft(
        iq_c,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=win,
        center=True,
        return_complex=True,
    )
    stft = torch.fft.fftshift(stft, dim=1)
    log_power = torch.log(torch.abs(stft) ** 2 + eps).unsqueeze(1)  # [B, 1, F, T]
    if log_power.shape[-2:] != (target_f, target_t):
        log_power = F.interpolate(log_power, size=(target_f, target_t), mode="bilinear", align_corners=False)
    mean = log_power.mean(dim=(-2, -1), keepdim=True)
    std = log_power.std(dim=(-2, -1), keepdim=True)
    out = torch.where(std > eps, (log_power - mean) / std, log_power - mean)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).float()


def build_cnn_datasets(
    samples_per_class: int = 6000,
    seed: int = 20261226,
    use_cspb: bool = True,
    cspb_max_per_class: int = 2500,
    cspb_dir: Optional[str] = None,
    save_cache: bool = True,
):
    rng = np.random.default_rng(seed)
    pre = IQPreprocessorV2(remove_dc=True, normalize_rms=True)
    active = list(ACTIVE_CLASSES)
    total = samples_per_class * len(active)

    cache_candidates = [DATASET_CACHE]
    if Path("/kaggle/input").exists():
        cache_candidates.extend(sorted(Path("/kaggle/input").rglob(DATASET_CACHE.name)))
    loaded_cache = next((p for p in cache_candidates if p.exists()), None)

    if loaded_cache is not None:
        print(f"\n[1/3] Loading cached dataset from {loaded_cache} ({loaded_cache.stat().st_size / (1024**2):.1f} MB)...")
        d = np.load(loaded_cache, allow_pickle=False)
        x1d_np, y_np, snrs = d["x1d"], d["y"], d["snrs"]
        groups = d["groups"] if "groups" in d else np.array([f"g_{i}" for i in range(len(y_np))])
        sources = d["sources"] if "sources" in d else np.zeros(len(y_np), dtype=np.int8)
        x1d = torch.from_numpy(x1d_np)
        y = torch.from_numpy(y_np).long()
    else:
        cspb_windows: Dict[str, List[Tuple[np.ndarray, float, str]]] = {}
        if use_cspb:
            cspb_windows = load_cspb28_real_windows(
                max_per_class=min(cspb_max_per_class, samples_per_class),
                max_windows_per_file=2,
                n_samples=2048,
                seed=seed,
                cspb_dir=cspb_dir,
            )

        # Store raw x1d only (~16 KB/win); 2D STFT spectrograms are computed on the fly on GPU.
        x1d = torch.empty((total, 2, 2048), dtype=torch.float32)
        y = torch.empty(total, dtype=torch.long)
        snrs = np.empty(total, dtype=np.float32)
        group_list: List[str] = []
        sources = np.empty(total, dtype=np.int8)
        write_idx = 0
        print(f"\n[1/3] Building Hybrid dataset (GPU on-the-fly STFT): ~{total:,} IQ windows ({samples_per_class:,}/class x {len(active)} classes)...")
        t0 = time.time()
        with tqdm(total=total, desc="Hybrid RF Waveforms", unit="sig", dynamic_ncols=True) as pbar:
            for mod in active:
                cls_id = CLASS_NAME_TO_ID[mod]
                real_items = cspb_windows.get(mod, [])
                for iq, snr_db, gid in real_items[:samples_per_class]:
                    iq_clean = pre.process(iq)
                    x1d[write_idx] = iq_to_tensor_1d(iq_clean)
                    y[write_idx] = cls_id
                    snrs[write_idx] = float(snr_db)
                    group_list.append(gid)
                    sources[write_idx] = 1  # 1 = real CSPB.ML.2018R2
                    write_idx += 1
                    pbar.update(1)

                n_synth = max(0, samples_per_class - len(real_items))
                for s_idx in range(n_synth):
                    iq, snr_db = synth_iq_window(mod, rng, 2048)
                    iq_clean = pre.process(iq)
                    x1d[write_idx] = iq_to_tensor_1d(iq_clean)
                    y[write_idx] = cls_id
                    snrs[write_idx] = float(snr_db)
                    group_list.append(f"synth_{mod}_{s_idx:06d}")
                    sources[write_idx] = 0  # 0 = physics-based synthetic
                    write_idx += 1
                    pbar.update(1)
        x1d = x1d[:write_idx]
        y = y[:write_idx]
        snrs = snrs[:write_idx]
        sources = sources[:write_idx]
        n_real = int(sources.sum())
        print(f"   Built {write_idx:,} signals in {time.time() - t0:.1f}s "
              f"(real={n_real:,}, synth={write_idx - n_real:,}) | x1d RAM={x1d.numel()*4/(1024**3):.2f} GB")

        groups = np.array(group_list)

        if save_cache:
            np.savez(
                DATASET_CACHE,
                x1d=x1d.numpy(),
                y=y.numpy(),
                snrs=snrs,
                groups=groups,
                sources=sources,
                classes=np.array(active),
            )
            print(f"   Cached 1D I/Q hybrid dataset to {DATASET_CACHE} ({DATASET_CACHE.stat().st_size / (1024**2):.1f} MB)")

    tr_idx, va_idx, te_idx = _group_stratified_split(y.numpy(), groups, train_ratio=0.70, val_ratio=0.15, seed=seed)
    assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Leakage between train and val!"
    assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0, "Leakage between train and test!"
    assert len(set(groups[va_idx]) & set(groups[te_idx])) == 0, "Leakage between val and test!"
    print(f"   Group-stratified split (70/15/15, zero leakage): train={len(tr_idx):,} | val={len(va_idx):,} | test={len(te_idx):,}")
    return (
        (x1d[tr_idx], y[tr_idx]),
        (x1d[va_idx], y[va_idx], snrs[va_idx]),
        (x1d[te_idx], y[te_idx], snrs[te_idx]),
    )


def load_pretrained_if_available(model: nn.Module, ckpt_name: str) -> None:
    patterns = [
        f"/kaggle/input/**/{ckpt_name}",
        str(ROOT / "checkpoints" / ckpt_name),
        str(OUT_DIR / ckpt_name),
    ]
    matches: List[str] = []
    for pat in patterns:
        matches.extend(glob.glob(pat, recursive=True))
    if not matches:
        print(f"   [Init] No existing {ckpt_name} found — training from scratch.")
        return
    path = matches[0]
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        print(f"   [Fine-Tune] Loaded pretrained weights from {path}")
    except Exception as exc:
        print(f"   [Init] Could not load {path} ({exc}) — training from scratch.")


def print_locked_accuracy_table(y_true: np.ndarray, y_pred: np.ndarray, title: str) -> float:
    overall = accuracy_score(y_true, y_pred) * 100.0
    print("\n" + "=" * 68)
    print(f"  {title}")
    print("=" * 68)
    print(f"  {'CLASS':<12} | {'SAMPLES':>7} | {'ACCURACY':>9} | {'BAR'}")
    print("-" * 68)
    for mod in ACTIVE_CLASSES:
        cid = CLASS_NAME_TO_ID[mod]
        mask = (y_true == cid)
        n = int(mask.sum())
        acc = float((y_pred[mask] == cid).mean() * 100.0) if n > 0 else 0.0
        bar = "█" * int(acc / 5.0) + "░" * (20 - int(acc / 5.0))
        print(f"  {mod:<12} | {n:>7} | {acc:>8.2f}% | {bar}")
    print("-" * 68)
    print(f"  {'OVERALL':<12} | {len(y_true):>7} | {overall:>8.2f}%")
    print("=" * 68 + "\n")
    return overall


# Mild extra gradient weighting for hard high-order boundary classes
_HARD_CLASS_WEIGHT_BOOST = {
    "16PSK": 1.20,
    "32QAM": 1.25,
    "64QAM": 1.25,
    "256QAM": 1.30,
    "4-ASK": 1.15,
    "8-ASK": 1.20,
}


def _build_class_weights(device: torch.device) -> torch.Tensor:
    w = torch.ones(NUM_CLASSES_V2, dtype=torch.float32, device=device)
    for mod, boost in _HARD_CLASS_WEIGHT_BOOST.items():
        if mod in ACTIVE_CLASSES and mod in CLASS_NAME_TO_ID:
            w[CLASS_NAME_TO_ID[mod]] = boost
    return w


def _eval_branch_epoch(model: nn.Module, loader: DataLoader, use_amp: bool, compute_spec_on_gpu: bool = False) -> Tuple[float, float, float]:
    model.eval()
    preds, targs, t3 = [], [], 0
    with torch.no_grad():
        for bx, by in loader:
            bx_dev = bx.to(DEVICE, non_blocking=True)
            if compute_spec_on_gpu:
                bx_dev = _batch_iq_to_spec2d(bx_dev)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(bx_dev)
            logits = out[0] if isinstance(out, tuple) else out
            preds.extend(torch.argmax(logits, -1).cpu().numpy())
            by_np = by.numpy()
            targs.extend(by_np)
            k = min(3, logits.shape[-1])
            top3 = torch.topk(logits, k, -1).indices.cpu().numpy()
            for i, t in enumerate(by_np):
                if t in top3[i]:
                    t3 += 1
    acc = accuracy_score(targs, preds)
    f1 = f1_score(targs, preds, average="macro", zero_division=0)
    top3_acc = t3 / max(1, len(targs))
    return acc, f1, top3_acc


def train_cnn_branch(
    model: nn.Module,
    ckpt_name: str,
    train_x,
    train_y,
    val_x,
    val_y,
    ckpt_path: Path,
    warmup_epochs: int = 4,
    epochs: int = 30,
    warmup_lr: float = 1e-4,
    lr: float = 5e-4,
    batch_size: int = 256,
    patience: int = 8,
    compute_spec_on_gpu: bool = False,
):
    arch_name = model.__class__.__name__
    load_pretrained_if_available(model, ckpt_name)
    model = model.to(DEVICE)
    if NUM_GPUS > 1:
        print(f"   [Dual-GPU] Wrapping {arch_name} with nn.DataParallel across {NUM_GPUS} GPUs")
        model = nn.DataParallel(model)
        batch_size = batch_size * NUM_GPUS

    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    class_weights = _build_class_weights(DEVICE)
    crit = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    eff_bs = min(batch_size, max(8, len(train_y)))
    tr_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=len(train_y) > eff_bs,
        num_workers=0,
        pin_memory=use_amp,
    )
    va_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=min(batch_size, max(8, len(val_y))),
        shuffle=False,
        num_workers=0,
        pin_memory=use_amp,
    )

    best_f1, best_top1, best_top3, best_state = -1.0, 0.0, 0.0, None
    no_improve = 0

    def _run_stage(stage_label: str, n_epochs: int, opt: AdamW, sched: Optional[CosineAnnealingLR], allow_early_stop: bool):
        nonlocal best_f1, best_top1, best_top3, best_state, no_improve
        for ep in range(1, n_epochs + 1):
            model.train()
            tr_loss = 0.0
            n_seen = 0
            pbar = tqdm(tr_loader, desc=f"[{arch_name}] {stage_label} {ep:02d}/{n_epochs:02d}", leave=False, dynamic_ncols=True)
            for bx, by in pbar:
                bx, by = bx.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
                if compute_spec_on_gpu:
                    bx = _batch_iq_to_spec2d(bx)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(bx)
                    logits = out[0] if isinstance(out, tuple) else out
                    loss = crit(logits, by)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                tr_loss += loss.item() * len(by)
                n_seen += len(by)
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            if sched is not None:
                sched.step()

            acc, f1, top3_acc = _eval_branch_epoch(model, va_loader, use_amp, compute_spec_on_gpu=compute_spec_on_gpu)
            cur_lr = opt.param_groups[0]["lr"]
            print(
                f"   [{arch_name}] {stage_label} {ep:02d}/{n_epochs:02d} | LR={cur_lr:.2e} | "
                f"Loss={tr_loss/max(1, n_seen):.4f} | Val Top1={acc*100:.2f}% | "
                f"Top3={top3_acc*100:.2f}% | F1={f1*100:.2f}%"
            )
            if acc > best_top1 or (abs(acc - best_top1) < 1e-6 and f1 > best_f1):
                best_top1, best_f1, best_top3 = acc, f1, top3_acc
                raw_mod = model.module if isinstance(model, nn.DataParallel) else model
                best_state = {k: v.cpu().clone() for k, v in raw_mod.state_dict().items()}
                no_improve = 0
            elif allow_early_stop:
                no_improve += 1
                if no_improve >= patience:
                    print(f"   [{arch_name}] Early stopping after {patience} epochs without improvement.")
                    break

    # Phase A: Warmup (low LR, stabilizes newly activated 6 classes without hurting pretrained 10)
    if warmup_epochs > 0:
        opt_a = AdamW(model.parameters(), lr=warmup_lr, weight_decay=1e-4)
        _run_stage("PhaseA", warmup_epochs, opt_a, None, allow_early_stop=False)

    # Phase B: Full fine-tune (cosine schedule 5e-4 -> 1e-6, mild hard-class weighting)
    if epochs > 0:
        opt_b = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched_b = CosineAnnealingLR(opt_b, T_max=epochs, eta_min=1e-6)
        _run_stage("PhaseB", epochs, opt_b, sched_b, allow_early_stop=True)

    raw_mod = model.module if isinstance(model, nn.DataParallel) else model
    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in raw_mod.state_dict().items()}
    torch.save({
        "state_dict": best_state,
        "model_architecture": arch_name,
        "classes": list(MODULATION_CLASSES_V2),
        "active_classes": list(ACTIVE_CLASSES),
        "class_schema_version": CLASS_SCHEMA_VERSION,
        "num_classes": NUM_CLASSES_V2,
        "input_shape": [2, 2048] if isinstance(raw_mod, ResNet1DV2) else [1, 128, 128],
        "dataset_name": "CSPB.ML.2018R2 (28 batches) + Hybrid16 Synthetic",
        "schedule": f"2-stage (warmup={warmup_epochs}@{warmup_lr:.0e}, cosine={epochs}@{lr:.0e}->1e-6, label_smoothing=0.05)",
        "metrics": {
            "best_val_top1": float(best_top1),
            "best_val_macro_f1": float(best_f1),
            "val_top3_accuracy": float(best_top3),
        },
    }, ckpt_path)
    raw_mod.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return raw_mod


def _fit_temperature_nll(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, float]:
    """Fits scalar temperature T minimizing NLL on held-out validation logits."""
    def _nll(temp: float) -> float:
        return float(F.cross_entropy(logits / float(temp), labels).item())
    res = sp_optimize.minimize_scalar(_nll, bounds=(0.3, 5.0), method="bounded")
    return float(res.x), float(res.fun)


def _print_snr_bucket_table(y_true: np.ndarray, y_pred: np.ndarray, snrs: np.ndarray) -> Dict[str, Dict[str, Any]]:
    buckets = [(-99.0, 0.0, "< 0 dB"), (0.0, 6.0, "0-6 dB"), (6.0, 12.0, "6-12 dB"), (12.0, 18.0, "12-18 dB"), (18.0, 99.0, ">= 18 dB")]
    results: Dict[str, Dict[str, Any]] = {}
    print("\n" + "=" * 54)
    print("  ACCURACY VS SNR BUCKET (CALIBRATED FUSION)")
    print("=" * 54)
    print(f"  {'SNR BUCKET':<12} | {'SAMPLES':>7} | {'ACCURACY':>9}")
    print("-" * 54)
    for lo, hi, label in buckets:
        mask = (snrs >= lo) & (snrs < hi)
        n = int(mask.sum())
        acc = float((y_pred[mask] == y_true[mask]).mean() * 100.0) if n > 0 else 0.0
        results[label] = {"samples": n, "accuracy_pct": round(acc, 2)}
        print(f"  {label:<12} | {n:>7} | {acc:>8.2f}%")
    print("=" * 54 + "\n")
    return results


def calibrate_and_eval_fusion(m1d, m2d, val_1d, val_y, test_1d, test_y, test_snr):
    def get_logits(m, x, is_2d: bool = False):
        m.eval()
        outs = []
        with torch.no_grad():
            for bx, in DataLoader(TensorDataset(x), batch_size=128):
                bx_dev = bx.to(DEVICE)
                if is_2d:
                    bx_dev = _batch_iq_to_spec2d(bx_dev)
                o = m(bx_dev)
                outs.append((o[0] if isinstance(o, tuple) else o).cpu())
        return torch.cat(outs, 0)

    v_l1, v_l2 = get_logits(m1d, val_1d, False), get_logits(m2d, val_1d, True)
    t_l1, t_l2 = get_logits(m1d, test_1d, False), get_logits(m2d, test_1d, True)
    vy_np, ty_np = val_y.numpy(), test_y.numpy()

    # Step 1: Fit per-model temperatures via exact NLL minimization on validation set
    t1, nll_1d = _fit_temperature_nll(v_l1, val_y)
    t2, nll_2d = _fit_temperature_nll(v_l2, val_y)
    v_p1 = F.softmax(v_l1 / t1, -1).numpy()
    v_p2 = F.softmax(v_l2 / t2, -1).numpy()

    # Step 2: Grid-search fusion weight w_1d in [0.50, 0.85]
    best_w1, best_acc, best_nll = 0.65, -1.0, float("inf")
    for w1 in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        w2 = round(1.0 - w1, 2)
        p = np.clip(w1 * v_p1 + w2 * v_p2, 1e-12, 1.0)
        acc = accuracy_score(vy_np, np.argmax(p, -1))
        nll = float(-np.mean(np.log(p[np.arange(len(vy_np)), vy_np])))
        if acc > best_acc or (abs(acc - best_acc) < 1e-6 and nll < best_nll):
            best_acc, best_nll, best_w1 = acc, nll, w1
    w1, w2 = best_w1, round(1.0 - best_w1, 2)

    p_test = w1 * F.softmax(t_l1 / t1, -1).numpy() + w2 * F.softmax(t_l2 / t2, -1).numpy()
    pred_test = np.argmax(p_test, -1)
    overall = accuracy_score(ty_np, pred_test) * 100.0
    macro_f1 = f1_score(ty_np, pred_test, average="macro", zero_division=0) * 100.0
    mask_10db = test_snr >= 10.0
    acc_10db = float(accuracy_score(ty_np[mask_10db], pred_test[mask_10db]) * 100.0) if mask_10db.any() else 0.0

    print(f"\n[Fusion Calibrated (NLL)] w_1d={w1}, w_2d={w2}, T_1d={t1:.3f} (NLL={nll_1d:.4f}), T_2d={t2:.3f} (NLL={nll_2d:.4f})")
    print(f"   Test Overall Top-1: {overall:.2f}% | Macro-F1: {macro_f1:.2f}% | SNR >= 10 dB Top-1: {acc_10db:.2f}% (R2 target >= 90%)")

    print_locked_accuracy_table(ty_np, np.argmax(t_l1.numpy(), -1), "TEST REPORT: ResNet1DV2 (1D Raw IQ)")
    print_locked_accuracy_table(ty_np, np.argmax(t_l2.numpy(), -1), "TEST REPORT: SpectrogramCNN2DV2 (2D STFT)")
    print_locked_accuracy_table(ty_np, pred_test, f"TEST REPORT: CALIBRATED FUSION (SNR>=10dB: {acc_10db:.2f}%)")
    snr_buckets = _print_snr_bucket_table(ty_np, pred_test, test_snr)

    class_ids = [CLASS_NAME_TO_ID[c] for c in ACTIVE_CLASSES]
    cm = confusion_matrix(ty_np, pred_test, labels=class_ids)
    with open(OUT_DIR / "confusion_matrix_16class.json", "w", encoding="utf-8") as f:
        json.dump({
            "classes": list(ACTIVE_CLASSES),
            "confusion_matrix": cm.tolist(),
            "snr_buckets": snr_buckets,
            "test_top1_pct": round(overall, 2),
            "test_macro_f1_pct": round(macro_f1, 2),
            "test_top1_snr_ge_10db_pct": round(acc_10db, 2),
        }, f, indent=2)

    with open(OUT_DIR / "fusion_calibration.json", "w", encoding="utf-8") as f:
        json.dump({
            "weight_1d": w1,
            "weight_2d": w2,
            "temperature_1d": round(t1, 4),
            "temperature_2d": round(t2, 4),
            "val_nll_1d": round(nll_1d, 4),
            "val_nll_2d": round(nll_2d, 4),
            "test_top1": overall,
            "test_macro_f1": macro_f1,
            "test_top1_snr_ge_10db": acc_10db,
            "active_classes": list(ACTIVE_CLASSES),
            "dataset": "CSPB.ML.2018R2 (28 batches) + Hybrid16 Synthetic",
        }, f, indent=2)


def train_symbol_rate_xgb():
    print("\n[2/4] Training XGBoostSymbolRateRanker across continuous bauds + FSK/PSK/QAM...")
    from astra_symbol_rate.src.dataset_builder import build_candidate_dataset_from_signals
    from astra_symbol_rate.src.utils import generate_synthetic_signal
    from astra_symbol_rate.src.xgboost_ranker import XGBoostSymbolRateRanker
    from sklearn.model_selection import GroupShuffleSplit

    rng = np.random.default_rng(123)
    mods = ["2-FSK", "4-FSK", "BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM"]
    rates = [1200, 2400, 4800, 7350, 9600, 10000, 14200, 19200, 25000, 38400]
    signals_data = []
    for i in range(1050):
        mod = mods[i % len(mods)]
        rate = float(rates[(i // len(mods)) % len(rates)])
        fs = float(rng.choice([96000.0, 192000.0, 200000.0, 384000.0]))
        while fs / rate < 3.0:
            fs *= 2.0
        iq, meta = generate_synthetic_signal(
            mod_type=mod, symbol_rate_hz=rate, sample_rate_hz=fs,
            num_symbols=1024, snr_db=float(rng.choice([-2, 2, 6, 10, 15, 20])),
            cfo_hz=float(rng.uniform(-1500, 1500)), seed=500 + i
        )
        meta["signal_id"] = f"sr_{i:05d}"
        meta["true_symbol_rate_hz"] = rate
        signals_data.append((iq, meta))

    ds = build_candidate_dataset_from_signals(signals_data, tolerance_percent=3.0)
    X, y, groups = ds["X"], ds["y"], ds["groups"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, va = next(gss.split(X, y, groups=groups))
    ranker = XGBoostSymbolRateRanker(n_estimators=400, max_depth=6, learning_rate=0.05)
    ranker.fit(X[tr], y[tr], eval_set=(X[va], y[va]), verbose=False)
    ranker.save(str(OUT_DIR / "symbol_rate_ranker.joblib"))
    print(f"   Saved symbol_rate_ranker.joblib (candidate recall={ds['candidate_recall']:.2%})")


def train_bitstream_transformer():
    print("\n[3/4] Training BitstreamStructureModel (1D CNN + Transformer)...")
    from astra_bitstream_transformer.src.models import ASTRABitstreamCNNTransformer
    from astra_bitstream_transformer.src.dataset import BitstreamStructureDataset
    from astra_bitstream_transformer.src.train import train_bitstream_model
    from astra_bitstream_transformer.src.utils import generate_annotated_synthetic_stream

    rng = np.random.default_rng(99)
    wins, masks, lbls = [], [], []
    seq_len = 1024
    for i in range(900):
        _, ch, lb, _ = generate_annotated_synthetic_stream(
            frame_length=int(rng.choice([256, 512])),
            num_frames=4,
            sync_word_hex=str(rng.choice(["EB90", "1ACFFC1D"])),
            header_length=32,
            crc_length=16,
            padding_length=int(rng.choice([0, 16, 32])),
            prefix_noise_bits=int(rng.integers(0, 96)),
            ber=float(rng.choice([0.0, 0.01, 0.03])),
            seed=1000 + i,
        )
        if ch.shape[1] >= seq_len:
            wins.append(ch[:, :seq_len])
            lbls.append(lb[:seq_len])
            masks.append(np.zeros(seq_len, dtype=bool))
        else:
            pad = seq_len - ch.shape[1]
            wins.append(np.pad(ch, ((0, 0), (0, pad))))
            lbls.append(np.pad(lb, (0, pad), constant_values=-100))
            m = np.zeros(seq_len, dtype=bool)
            m[ch.shape[1]:] = True
            masks.append(m)

    wins, masks, lbls = np.array(wins, np.float32), np.array(masks, bool), np.array(lbls, np.int64)
    n_tr = int(0.85 * len(wins))
    tr_ds = BitstreamStructureDataset(wins[:n_tr], masks[:n_tr], lbls[:n_tr])
    va_ds = BitstreamStructureDataset(wins[n_tr:], masks[n_tr:], lbls[n_tr:])
    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False)

    model = ASTRABitstreamCNNTransformer().to(DEVICE)
    train_bitstream_model(
        model, tr_loader, va_loader,
        config={"epochs": 15, "learning_rate": 4e-4, "early_stopping_patience": 5},
        checkpoint_dir=str(OUT_DIR / "bitstream_transformer"),
        device=DEVICE,
    )


def main():
    global ACTIVE_CLASSES, DATASET_CACHE
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-class", type=int, default=int(os.environ.get("ASTRA_SAMPLES_PER_CLASS", "6000")))
    parser.add_argument("--cspb-max-per-class", type=int, default=int(os.environ.get("ASTRA_CSPB_MAX_PER_CLASS", "2500")))
    parser.add_argument("--no-cspb", action="store_true", help="Skip CSPB.ML.2018R2 (synthetic only)")
    parser.add_argument("--cspb-dir", type=str, default=os.environ.get("ASTRA_CSPB_DIR"), help="Local/Kaggle folder containing signal_record_C_2023.txt and CSPB zips or extracted .tim files")
    parser.add_argument("--locked10", action="store_true", help="Use legacy 10 locked classes instead of full 16")
    parser.add_argument("--no-cache", action="store_true", help="Do not write .npz dataset cache")
    parser.add_argument("--dry-run-dataset", action="store_true", help="Build & verify dataset only, skip GPU training")
    parser.add_argument("--warmup-epochs", type=int, default=int(os.environ.get("ASTRA_WARMUP_EPOCHS", "4")))
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("ASTRA_EPOCHS", "30")))
    parser.add_argument("--patience", type=int, default=int(os.environ.get("ASTRA_PATIENCE", "8")))
    parser.add_argument("--all", action="store_true", help="Also train XGBoost symbol-rate ranker & Bitstream transformer")
    args, _ = parser.parse_known_args()

    if args.locked10:
        ACTIVE_CLASSES = list(LOCKED_CLASSES)
        DATASET_CACHE = DATASET_CACHE.parent / "astra_rf_dataset_locked10.npz"
    else:
        ACTIVE_CLASSES = list(FULL_16_CLASSES)

    (tr1d, try_), (va1d, vay, _), (te1d, tey, tesnr) = build_cnn_datasets(
        samples_per_class=args.samples_per_class,
        use_cspb=not args.no_cspb,
        cspb_max_per_class=args.cspb_max_per_class,
        cspb_dir=args.cspb_dir,
        save_cache=not args.no_cache,
    )

    if args.dry_run_dataset:
        spec_check = _batch_iq_to_spec2d(tr1d[:8].to(DEVICE))
        print(
            f"[DRY-RUN OK] x1d={tuple(tr1d.shape)} x2d_gpu={tuple(spec_check.shape)} "
            f"classes={len(np.unique(torch.cat([try_, vay, tey]).numpy()))}/{len(ACTIVE_CLASSES)} "
            f"finite_1d={bool(torch.isfinite(tr1d).all())} finite_2d={bool(torch.isfinite(spec_check).all())}"
        )
        return

    print("\n[2/3] Training ResNet1DV2 (1D Raw IQ) on", DEVICE)
    m1d = train_cnn_branch(
        ResNet1DV2(in_channels=2, num_classes=NUM_CLASSES_V2),
        "astra_resnet1d_v2.pt",
        tr1d, try_, va1d, vay,
        OUT_DIR / "astra_resnet1d_v2.pt",
        warmup_epochs=args.warmup_epochs, epochs=args.epochs, warmup_lr=1e-4, lr=5e-4, batch_size=256, patience=args.patience,
        compute_spec_on_gpu=False,
    )

    print("\n[3/3] Training SpectrogramCNN2DV2 (2D STFT on GPU) on", DEVICE)
    m2d = train_cnn_branch(
        SpectrogramCNN2DV2(in_channels=1, num_classes=NUM_CLASSES_V2),
        "astra_spectrogram_cnn_v2.pt",
        tr1d, try_, va1d, vay,
        OUT_DIR / "astra_spectrogram_cnn_v2.pt",
        warmup_epochs=args.warmup_epochs, epochs=args.epochs, warmup_lr=1e-4, lr=5e-4, batch_size=256, patience=args.patience,
        compute_spec_on_gpu=True,
    )

    calibrate_and_eval_fusion(m1d, m2d, va1d, vay, te1d, tey, tesnr)

    if args.all:
        train_symbol_rate_xgb()
        train_bitstream_transformer()

    zip_path = OUT_DIR.parent / "astra_phase2_checkpoints.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in OUT_DIR.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(OUT_DIR))
    print(f"\n[DONE] Bundled CNN + Fusion checkpoints to: {zip_path}")
    print(f"       Download from Kaggle Output -> {zip_path.name} ({zip_path.stat().st_size / (1024**2):.1f} MB)")
    try:
        from IPython.display import FileLink, display
        if Path("/kaggle/working").exists():
            os.chdir("/kaggle/working")
            display(FileLink("astra_phase2_checkpoints.zip"))
            display(FileLink("astra_checkpoints/astra_resnet1d_v2.pt"))
            display(FileLink("astra_checkpoints/astra_spectrogram_cnn_v2.pt"))
            display(FileLink("astra_checkpoints/fusion_calibration.json"))
        else:
            display(FileLink(str(zip_path)))
    except Exception:
        pass


if __name__ == "__main__":
    main()
