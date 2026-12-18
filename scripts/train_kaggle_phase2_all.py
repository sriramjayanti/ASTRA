"""
ASTRA Phase-2 Kaggle Dual-GPU CNN Fine-Tuning & Calibration Script.

Focused on the Two CNN Models + 10 Locked R2 Preferences:
  Locked Classes: BPSK, QPSK, 8PSK, 2-FSK, 4-FSK, MSK, 16QAM, OOK, 4-ASK, UNKNOWN
  Models:
    1. ResNet1DV2 (1D Raw IQ Waveform CNN)
    2. SpectrogramCNN2DV2 (2D STFT Spectrogram CNN)
    3. Calibrated Late Fusion (w_1d, w_2d, T_1d, T_2d) + R2 >=90% @ >=10 dB check

Features:
  - In-memory RF physics generator (50,000 signals = 5,000/class) + .npz cache
  - Auto-loads existing Phase-2 checkpoints from repo / /kaggle/input for fine-tuning
  - Dual-GPU nn.DataParallel + PyTorch AMP (fp16) + num_workers=0 + tqdm tables
  - Bundles best weights into /kaggle/working/astra_phase2_checkpoints.zip
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score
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

LOCKED_CLASSES = [
    "BPSK", "QPSK", "8PSK", "2-FSK", "4-FSK", "MSK", "16QAM", "OOK", "4-ASK", "UNKNOWN"
]
CLASS_NAME_TO_ID = {c: i for i, c in enumerate(MODULATION_CLASSES_V2)}

OUT_DIR = Path("/kaggle/working/astra_checkpoints") if Path("/kaggle/working").exists() else (ROOT / "checkpoints_kaggle")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_CACHE = (Path("/kaggle/working") if Path("/kaggle/working").exists() else ROOT) / "astra_rf_dataset_locked10.npz"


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


def synth_iq_window(mod_name: str, rng: np.random.Generator, n_samples: int = 2048) -> Tuple[np.ndarray, float]:
    """Generates a balanced, multi-SPS, channel-impaired complex IQ window."""
    sps = int(rng.choice([4, 6, 8, 10, 12, 16, 20, 24]))
    fs = float(rng.choice([96000.0, 192000.0, 200000.0, 384000.0]))
    alpha = float(rng.uniform(0.20, 0.45))
    snr_db = float(rng.uniform(-2.0, 24.0))
    n_syms = math.ceil(n_samples / sps) + 32

    if mod_name == "BPSK":
        syms = rng.choice([-1.0, 1.0], size=n_syms).astype(np.complex64)
    elif mod_name == "QPSK":
        pts = np.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=np.complex64) / np.sqrt(2.0)
        syms = rng.choice(pts, size=n_syms)
    elif mod_name == "8PSK":
        pts = np.exp(1j * 2.0 * np.pi * np.arange(8) / 8.0).astype(np.complex64)
        syms = rng.choice(pts, size=n_syms)
    elif mod_name == "16QAM":
        g = np.array([-3, -1, 1, 3], dtype=np.float32)
        syms = ((rng.choice(g, n_syms) + 1j * rng.choice(g, n_syms)) / np.sqrt(10.0)).astype(np.complex64)
    elif mod_name == "OOK":
        syms = rng.choice([0.0, 1.0], size=n_syms).astype(np.complex64)
    elif mod_name == "4-ASK":
        pts = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.complex64) / np.sqrt(5.0)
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
        kind = int(rng.integers(0, 3))
        total_len = n_syms * sps
        if kind == 0:
            raw = (rng.normal(0, 1, total_len) + 1j * rng.normal(0, 1, total_len)).astype(np.complex64) / np.sqrt(2.0)
        elif kind == 1:
            t_cw = np.arange(total_len)
            f1, f2 = rng.uniform(-0.35, 0.35, size=2)
            raw = (0.5 * np.exp(1j * 2 * np.pi * f1 * t_cw) + 0.5 * np.exp(1j * 2 * np.pi * f2 * t_cw)).astype(np.complex64)
        else:
            t_ch = np.linspace(-1.0, 1.0, total_len)
            raw = np.exp(1j * np.pi * rng.uniform(5.0, 25.0) * (t_ch ** 2)).astype(np.complex64)

    if mod_name not in ("2-FSK", "4-FSK", "MSK", "UNKNOWN"):
        up = np.zeros(n_syms * sps, dtype=np.complex64)
        up[::sps] = syms
        raw = sp_signal.convolve(up, rrc_taps(sps, 8, alpha), mode="same").astype(np.complex64)

    start = int(rng.integers(sps * 2, max(sps * 2 + 1, len(raw) - n_samples - sps * 2)))
    sig = raw[start:start + n_samples].copy()

    # Multipath (50% prob)
    if rng.random() < 0.5:
        tau = int(rng.integers(1, 5))
        g2 = float(rng.uniform(0.05, 0.28)) * np.exp(1j * float(rng.uniform(0, 2 * np.pi)))
        sig[tau:] = sig[tau:] + g2 * sig[:-tau]

    # Phase + CFO (up to +-1.5% Fs)
    cfo_norm = float(rng.uniform(-0.015, 0.015))
    phi0 = float(rng.uniform(0, 2 * np.pi))
    sig = sig * np.exp(1j * (2.0 * np.pi * cfo_norm * np.arange(n_samples) + phi0))

    # IQ imbalance
    g_imb = float(rng.uniform(-0.04, 0.04))
    p_imb = float(rng.uniform(-0.04, 0.04))
    i_c = np.real(sig) * (1.0 + g_imb)
    q_c = np.imag(sig) * (1.0 - g_imb) + np.real(sig) * np.sin(p_imb)
    sig = (i_c + 1j * q_c).astype(np.complex64)

    # AWGN
    if mod_name != "UNKNOWN":
        p_sig = float(np.mean(np.abs(sig) ** 2)) + 1e-12
        p_noise = p_sig / (10.0 ** (snr_db / 10.0))
        noise = np.sqrt(p_noise / 2.0) * (rng.normal(0, 1, n_samples) + 1j * rng.normal(0, 1, n_samples))
        sig = (sig + noise).astype(np.complex64)

    return sig, snr_db


def build_cnn_datasets(samples_per_class: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    pre = IQPreprocessorV2(remove_dc=True, normalize_rms=True)
    total = samples_per_class * len(LOCKED_CLASSES)

    cache_candidates = [
        DATASET_CACHE,
        Path("/kaggle/input/astra-dataset") / DATASET_CACHE.name,
    ]
    loaded_cache = next((p for p in cache_candidates if p.exists()), None)

    if loaded_cache is not None:
        print(f"\n[1/3] Loading cached dataset from {loaded_cache} ({loaded_cache.stat().st_size / (1024**2):.1f} MB)...")
        d = np.load(loaded_cache)
        x1d_np, y_np, snrs = d["x1d"], d["y"], d["snrs"]
        x2d_list = []
        for i in tqdm(range(len(x1d_np)), desc="Building 2D spectrograms", unit="sig", dynamic_ncols=True):
            iq = x1d_np[i, 0] + 1j * x1d_np[i, 1]
            x2d_list.append(iq_to_spectrogram_2d(iq.astype(np.complex64)))
        x1d = torch.from_numpy(x1d_np)
        x2d = torch.stack(x2d_list)
        y = torch.from_numpy(y_np).long()
    else:
        x1d_list, x2d_list, y_list, snr_list = [], [], [], []
        print(f"\n[1/3] Generating {total:,} balanced IQ windows ({samples_per_class:,}/class x {len(LOCKED_CLASSES)} locked classes)...")
        t0 = time.time()
        with tqdm(total=total, desc="Generating RF Waveforms", unit="sig", dynamic_ncols=True) as pbar:
            for mod in LOCKED_CLASSES:
                cls_id = CLASS_NAME_TO_ID[mod]
                for _ in range(samples_per_class):
                    iq, snr_db = synth_iq_window(mod, rng, 2048)
                    iq_clean = pre.process(iq)
                    x1d_list.append(iq_to_tensor_1d(iq_clean))
                    x2d_list.append(iq_to_spectrogram_2d(iq_clean))
                    y_list.append(cls_id)
                    snr_list.append(snr_db)
                    pbar.update(1)
        print(f"   Generated {total:,} signals in {time.time() - t0:.1f}s")

        x1d = torch.stack(x1d_list)
        x2d = torch.stack(x2d_list)
        y = torch.tensor(y_list, dtype=torch.long)
        snrs = np.array(snr_list, dtype=np.float32)

        np.savez(DATASET_CACHE, x1d=x1d.numpy(), y=y.numpy(), snrs=snrs, classes=np.array(LOCKED_CLASSES))
        print(f"   Cached 1D I/Q dataset to {DATASET_CACHE} ({DATASET_CACHE.stat().st_size / (1024**2):.1f} MB)")

    perm = rng.permutation(len(y))
    n_train = int(0.80 * len(y))
    n_val = int(0.10 * len(y))
    tr_idx, va_idx, te_idx = perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]
    return (x1d[tr_idx], x2d[tr_idx], y[tr_idx]), (x1d[va_idx], x2d[va_idx], y[va_idx], snrs[va_idx]), (x1d[te_idx], x2d[te_idx], y[te_idx], snrs[te_idx])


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
    for mod in LOCKED_CLASSES:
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


def train_cnn_branch(model: nn.Module, ckpt_name: str, train_x, train_y, val_x, val_y, ckpt_path: Path, epochs: int = 20, lr: float = 5e-4, batch_size: int = 256):
    arch_name = model.__class__.__name__
    load_pretrained_if_available(model, ckpt_name)
    model = model.to(DEVICE)
    if NUM_GPUS > 1:
        print(f"   [Dual-GPU] Wrapping {arch_name} with nn.DataParallel across {NUM_GPUS} GPUs")
        model = nn.DataParallel(model)
        batch_size = batch_size * NUM_GPUS

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    crit = nn.CrossEntropyLoss(label_smoothing=0.04)
    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tr_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=use_amp)
    va_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_amp)

    best_f1, best_top1, best_top3, best_state = -1.0, 0.0, 0.0, None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        pbar = tqdm(tr_loader, desc=f"[{arch_name}] Ep {ep:02d}/{epochs:02d}", leave=False, dynamic_ncols=True)
        for bx, by in pbar:
            bx, by = bx.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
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
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        sched.step()

        model.eval()
        preds, targs, t3 = [], [], 0
        with torch.no_grad():
            for bx, by in va_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(bx.to(DEVICE, non_blocking=True))
                logits = out[0] if isinstance(out, tuple) else out
                preds.extend(torch.argmax(logits, -1).cpu().numpy())
                targs.extend(by.numpy())
                top3 = torch.topk(logits, 3, -1).indices.cpu().numpy()
                for i, t in enumerate(by.numpy()):
                    if t in top3[i]:
                        t3 += 1
        acc = accuracy_score(targs, preds)
        f1 = f1_score(targs, preds, average="macro", zero_division=0)
        top3_acc = t3 / len(targs)
        print(f"   [{arch_name}] Ep {ep:02d}/{epochs:02d} | Loss={tr_loss/len(train_y):.4f} | Val Top1={acc*100:.2f}% | Top3={top3_acc*100:.2f}% | F1={f1*100:.2f}%")
        if acc > best_top1 or (acc == best_top1 and f1 > best_f1):
            best_top1, best_f1, best_top3 = acc, f1, top3_acc
            raw_mod = model.module if isinstance(model, nn.DataParallel) else model
            best_state = {k: v.cpu() for k, v in raw_mod.state_dict().items()}

    raw_mod = model.module if isinstance(model, nn.DataParallel) else model
    torch.save({
        "state_dict": best_state,
        "model_architecture": arch_name,
        "classes": list(MODULATION_CLASSES_V2),
        "locked_classes": list(LOCKED_CLASSES),
        "class_schema_version": CLASS_SCHEMA_VERSION,
        "num_classes": NUM_CLASSES_V2,
        "input_shape": [2, 2048] if isinstance(raw_mod, ResNet1DV2) else [1, 128, 128],
        "metrics": {"best_val_top1": float(best_top1), "best_val_macro_f1": float(best_f1), "val_top3_accuracy": float(best_top3)},
    }, ckpt_path)
    raw_mod.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return raw_mod


def calibrate_and_eval_fusion(m1d, m2d, val_1d, val_2d, val_y, test_1d, test_2d, test_y, test_snr):
    def get_logits(m, x):
        m.eval()
        outs = []
        with torch.no_grad():
            for bx, in DataLoader(TensorDataset(x), batch_size=128):
                o = m(bx.to(DEVICE))
                outs.append((o[0] if isinstance(o, tuple) else o).cpu())
        return torch.cat(outs, 0)

    v_l1, v_l2 = get_logits(m1d, val_1d), get_logits(m2d, val_2d)
    t_l1, t_l2 = get_logits(m1d, test_1d), get_logits(m2d, test_2d)
    vy_np, ty_np = val_y.numpy(), test_y.numpy()

    best_cfg, best_acc = (0.75, 0.25, 1.0, 1.0), -1.0
    for w1 in [0.5, 0.65, 0.75, 0.85, 0.9]:
        w2 = round(1.0 - w1, 2)
        for t1 in [1.0, 1.5]:
            for t2 in [1.0, 1.5]:
                p = w1 * F.softmax(v_l1 / t1, -1).numpy() + w2 * F.softmax(v_l2 / t2, -1).numpy()
                acc = accuracy_score(vy_np, np.argmax(p, -1))
                if acc > best_acc:
                    best_acc, best_cfg = acc, (w1, w2, t1, t2)

    w1, w2, t1, t2 = best_cfg
    p_test = w1 * F.softmax(t_l1 / t1, -1).numpy() + w2 * F.softmax(t_l2 / t2, -1).numpy()
    pred_test = np.argmax(p_test, -1)
    overall = accuracy_score(ty_np, pred_test) * 100.0
    mask_10db = test_snr >= 10.0
    acc_10db = accuracy_score(ty_np[mask_10db], pred_test[mask_10db]) * 100.0
    print(f"\n[Fusion Calibrated] w_1d={w1}, w_2d={w2}, T_1d={t1}, T_2d={t2}")
    print(f"   Test Overall Top-1: {overall:.2f}% | Test SNR >= 10 dB Top-1: {acc_10db:.2f}% (R2 target >= 90%)")

    print_locked_accuracy_table(ty_np, np.argmax(t_l1.numpy(), -1), "TEST REPORT: ResNet1DV2 (1D Raw IQ)")
    print_locked_accuracy_table(ty_np, np.argmax(t_l2.numpy(), -1), "TEST REPORT: SpectrogramCNN2DV2 (2D STFT)")
    print_locked_accuracy_table(ty_np, pred_test, f"TEST REPORT: CALIBRATED FUSION (SNR>=10dB: {acc_10db:.2f}%)")

    with open(OUT_DIR / "fusion_calibration.json", "w") as f:
        json.dump({"weight_1d": w1, "weight_2d": w2, "temperature_1d": t1, "temperature_2d": t2, "test_top1": overall, "test_top1_snr_ge_10db": acc_10db}, f, indent=2)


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-class", type=int, default=int(os.environ.get("ASTRA_SAMPLES_PER_CLASS", "5000")))
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("ASTRA_EPOCHS", "20")))
    parser.add_argument("--all", action="store_true", help="Also train XGBoost symbol-rate ranker & Bitstream transformer")
    args, _ = parser.parse_known_args()

    (tr1d, tr2d, try_), (va1d, va2d, vay, _), (te1d, te2d, tey, tesnr) = build_cnn_datasets(samples_per_class=args.samples_per_class)

    print("\n[2/3] Training ResNet1DV2 (1D Raw IQ) on", DEVICE)
    m1d = train_cnn_branch(
        ResNet1DV2(in_channels=2, num_classes=NUM_CLASSES_V2),
        "astra_resnet1d_v2.pt",
        tr1d, try_, va1d, vay,
        OUT_DIR / "astra_resnet1d_v2.pt",
        epochs=args.epochs, lr=5e-4, batch_size=256,
    )

    print("\n[3/3] Training SpectrogramCNN2DV2 (2D STFT) on", DEVICE)
    m2d = train_cnn_branch(
        SpectrogramCNN2DV2(in_channels=1, num_classes=NUM_CLASSES_V2),
        "astra_spectrogram_cnn_v2.pt",
        tr2d, try_, va2d, vay,
        OUT_DIR / "astra_spectrogram_cnn_v2.pt",
        epochs=args.epochs, lr=5e-4, batch_size=256,
    )

    calibrate_and_eval_fusion(m1d, m2d, va1d, va2d, vay, te1d, te2d, tey, tesnr)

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
