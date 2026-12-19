"""
ASTRA Phase-2 Kaggle Dual-GPU Hybrid Fine-Tuning Script:
CSPB.ML.2018R2 (Real Spooner IQ) + Synthetic FSK/OOK/4-ASK/UNKNOWN.

- Streams CSPB.ML.2018R2 batches directly on Kaggle (deletes each .zip right after reading)
- Maps Spooner classes -> Locked R2 classes: BPSK, QPSK, 8PSK, MSK, 16QAM
- Synthesizes remaining Locked R2 classes: 2-FSK, 4-FSK, OOK, 4-ASK, UNKNOWN
- Fine-tunes ResNet1DV2 (1D IQ) + SpectrogramCNN2DV2 (2D STFT) with Dual-GPU DataParallel + AMP
- Calibrates Late Fusion & bundles astra_cspb_hybrid_checkpoints.zip with FileLink download
"""

from __future__ import annotations

import gc
import glob
import io
import json
import math
import os
import re
import struct
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal as sp_signal
from sklearn.metrics import accuracy_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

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
from astra_modulation_v2.dataset_builder import IQPreprocessorV2, iq_to_spectrogram_2d, iq_to_tensor_1d
from astra_modulation_v2.models.resnet1d import ResNet1DV2
from astra_modulation_v2.models.spectrogram_cnn import SpectrogramCNN2DV2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count() if DEVICE.type == "cuda" else 0
OUT_DIR = Path("/kaggle/working/astra_cspb_checkpoints") if Path("/kaggle/working").exists() else (ROOT / "checkpoints_cspb_kaggle")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"[ASTRA CSPB HYBRID] Device: {DEVICE} | GPUs: {NUM_GPUS} | Out: {OUT_DIR}")

LOCKED_CLASSES = ["BPSK", "QPSK", "8PSK", "2-FSK", "4-FSK", "MSK", "16QAM", "OOK", "4-ASK", "UNKNOWN"]
CSPB_MAP = {"bpsk": "BPSK", "qpsk": "QPSK", "8psk": "8PSK", "msk": "MSK", "16qam": "16QAM"}
SYNTH_ONLY_CLASSES = ["2-FSK", "4-FSK", "OOK", "4-ASK", "UNKNOWN"]
CLASS_NAME_TO_ID = {c: i for i, c in enumerate(MODULATION_CLASSES_V2)}
UA = {"User-Agent": "Mozilla/5.0"}

CSPB_META_URL = "https://cyclostationary.blog/wp-content/uploads/2023/09/signal_record_C_2023.txt"
CSPB_BATCH_URL = "https://cyclostationary.blog/wp-content/uploads/2023/09/CSPB.ML_.2018R2_{batch_id}.zip"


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
    sps = int(rng.choice([4, 6, 8, 10, 12, 16, 20, 24]))
    alpha = float(rng.uniform(0.20, 0.45))
    snr_db = float(rng.uniform(-2.0, 24.0))
    n_syms = math.ceil(n_samples / sps) + 32

    if mod_name == "BPSK":
        syms = rng.choice([-1.0, 1.0], size=n_syms).astype(np.complex64)
        up = np.zeros(n_syms * sps, dtype=np.complex64); up[::sps] = syms
        raw = sp_signal.convolve(up, rrc_taps(sps, 8, alpha), mode="same").astype(np.complex64)
    elif mod_name == "QPSK":
        pts = np.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=np.complex64) / np.sqrt(2.0)
        up = np.zeros(n_syms * sps, dtype=np.complex64); up[::sps] = rng.choice(pts, size=n_syms)
        raw = sp_signal.convolve(up, rrc_taps(sps, 8, alpha), mode="same").astype(np.complex64)
    elif mod_name == "8PSK":
        pts = np.exp(1j * 2.0 * np.pi * np.arange(8) / 8.0).astype(np.complex64)
        up = np.zeros(n_syms * sps, dtype=np.complex64); up[::sps] = rng.choice(pts, size=n_syms)
        raw = sp_signal.convolve(up, rrc_taps(sps, 8, alpha), mode="same").astype(np.complex64)
    elif mod_name == "16QAM":
        g = np.array([-3, -1, 1, 3], dtype=np.float32)
        up = np.zeros(n_syms * sps, dtype=np.complex64); up[::sps] = ((rng.choice(g, n_syms) + 1j * rng.choice(g, n_syms)) / np.sqrt(10.0)).astype(np.complex64)
        raw = sp_signal.convolve(up, rrc_taps(sps, 8, alpha), mode="same").astype(np.complex64)
    elif mod_name == "MSK":
        bits = rng.choice([-1.0, 1.0], size=n_syms)
        phase = np.cumsum(2.0 * np.pi * np.repeat(bits, sps) * (0.5 / (2.0 * sps))) + rng.uniform(0, 2 * np.pi)
        raw = np.exp(1j * phase).astype(np.complex64)
    elif mod_name == "OOK":
        syms = rng.choice([0.0, 1.0], size=n_syms).astype(np.complex64)
        up = np.zeros(n_syms * sps, dtype=np.complex64)
        up[::sps] = syms
        raw = sp_signal.convolve(up, rrc_taps(sps, 8, alpha), mode="same").astype(np.complex64)
    elif mod_name == "4-ASK":
        pts = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.complex64) / np.sqrt(5.0)
        up = np.zeros(n_syms * sps, dtype=np.complex64)
        up[::sps] = rng.choice(pts, size=n_syms)
        raw = sp_signal.convolve(up, rrc_taps(sps, 8, alpha), mode="same").astype(np.complex64)
    elif mod_name == "2-FSK":
        bits = rng.choice([-1.0, 1.0], size=n_syms)
        dev = float(rng.choice([0.75, 1.0, 1.25, 1.5])) / (2.0 * sps)
        phase = np.cumsum(2.0 * np.pi * np.repeat(bits, sps) * dev) + rng.uniform(0, 2 * np.pi)
        raw = np.exp(1j * phase).astype(np.complex64)
    elif mod_name == "4-FSK":
        lvls = rng.choice([-3.0, -1.0, 1.0, 3.0], size=n_syms)
        dev = float(rng.choice([0.35, 0.5, 0.7])) / (2.0 * sps)
        phase = np.cumsum(2.0 * np.pi * np.repeat(lvls, sps) * dev) + rng.uniform(0, 2 * np.pi)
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

    start = int(rng.integers(sps * 2, max(sps * 2 + 1, len(raw) - n_samples - sps * 2)))
    sig = raw[start:start + n_samples].copy()
    if rng.random() < 0.5:
        tau = int(rng.integers(1, 5))
        g2 = float(rng.uniform(0.05, 0.25)) * np.exp(1j * float(rng.uniform(0, 2 * np.pi)))
        sig[tau:] = sig[tau:] + g2 * sig[:-tau]
    cfo_norm = float(rng.uniform(-0.015, 0.015))
    sig = sig * np.exp(1j * (2.0 * np.pi * cfo_norm * np.arange(n_samples) + float(rng.uniform(0, 2 * np.pi))))
    if mod_name != "UNKNOWN":
        p_sig = float(np.mean(np.abs(sig) ** 2)) + 1e-12
        p_noise = p_sig / (10.0 ** (snr_db / 10.0))
        sig = (sig + np.sqrt(p_noise / 2.0) * (rng.normal(0, 1, n_samples) + 1j * rng.normal(0, 1, n_samples))).astype(np.complex64)
    return sig, snr_db


def fetch_cspb_metadata() -> Dict[int, Tuple[str, float]]:
    print("[1/4] Downloading CSPB.ML.2018R2 ground-truth metadata...")
    r = requests.get(CSPB_META_URL, headers=UA, timeout=30)
    r.raise_for_status()
    meta: Dict[int, Tuple[str, float]] = {}
    for line in r.text.splitlines():
        parts = line.split()
        if len(parts) >= 8:
            sig_id = int(parts[0])
            mod_raw = parts[1].lower()
            if mod_raw in CSPB_MAP:
                snr_db = float(parts[7])
                meta[sig_id] = (CSPB_MAP[mod_raw], snr_db)
    print(f"   Parsed {len(meta):,} locked-class records (BPSK, QPSK, 8PSK, MSK, 16QAM)")
    return meta


def build_hybrid_dataset(num_cspb_batches: int = 28, per_batch_per_class: int = 100, synth_per_class: int = 2800, seed: int = 42):
    rng = np.random.default_rng(seed)
    pre = IQPreprocessorV2(remove_dc=True, normalize_rms=True)
    meta = fetch_cspb_metadata()

    x1d_list, x2d_list, y_list, snr_list = [], [], [], []
    cspb_counts = {c: 0 for c in CSPB_MAP.values()}
    tmp_zip = Path("/tmp/cspb_batch.zip") if Path("/tmp").exists() else Path("cspb_batch.zip")

    print(f"[2/4] Streaming ALL {num_cspb_batches} CSPB.ML.2018R2 batches ({per_batch_per_class}/class/batch, auto-deleting each zip)...")
    for b in range(1, num_cspb_batches + 1):
        batch_counts = {c: 0 for c in CSPB_MAP.values()}
        url = CSPB_BATCH_URL.format(batch_id=b)
        with requests.get(url, headers=UA, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total_b = int(resp.headers.get("Content-Length", 0))
            with open(tmp_zip, "wb") as f, tqdm(total=total_b, unit="B", unit_scale=True, desc=f"Downloading Batch {b}/{num_cspb_batches}", leave=False) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            names = [n for n in zf.namelist() if n.endswith(".tim")]
            for fname in tqdm(names, desc=f"Parsing Batch {b}/{num_cspb_batches}", unit="sig", leave=False):
                m = re.search(r"(\d+)", Path(fname).stem)
                if not m:
                    continue
                sig_id = int(m.group(1))
                if sig_id not in meta:
                    continue
                mod_name, snr_db = meta[sig_id]
                if batch_counts[mod_name] >= per_batch_per_class:
                    continue
                cls_id = CLASS_NAME_TO_ID[mod_name]
                raw = zf.read(fname)
                if len(raw) < 8 + 2048 * 8:
                    continue
                arr = np.frombuffer(raw[8:], dtype=np.float32)
                iq_full = (arr[0::2] + 1j * arr[1::2]).astype(np.complex64)
                if len(iq_full) < 2048:
                    continue
                st = int(rng.integers(0, len(iq_full) - 2048 + 1))
                iq_clean = pre.process(iq_full[st:st + 2048])
                x1d_list.append(iq_to_tensor_1d(iq_clean))
                x2d_list.append(iq_to_spectrogram_2d(iq_clean))
                y_list.append(cls_id)
                snr_list.append(snr_db)
                batch_counts[mod_name] += 1
                cspb_counts[mod_name] += 1
                if all(v >= per_batch_per_class for v in batch_counts.values()):
                    break

        tmp_zip.unlink(missing_ok=True)
        gc.collect()
        print(f"   Batch {b} ingested -> CSPB counts: {cspb_counts}")

    print(f"[3/4] Synthesizing {synth_per_class:,}/class across ALL 10 Locked Classes (prevents domain forgetting)...")
    with tqdm(total=synth_per_class * len(LOCKED_CLASSES), desc="Synthesizing Locked-10", unit="sig", dynamic_ncols=True) as pbar:
        for mod in LOCKED_CLASSES:
            cls_id = CLASS_NAME_TO_ID[mod]
            for _ in range(synth_per_class):
                iq, snr_db = synth_iq_window(mod, rng, 2048)
                iq_clean = pre.process(iq)
                x1d_list.append(iq_to_tensor_1d(iq_clean))
                x2d_list.append(iq_to_spectrogram_2d(iq_clean))
                y_list.append(cls_id)
                snr_list.append(snr_db)
                pbar.update(1)

    x1d = torch.stack(x1d_list)
    x2d = torch.stack(x2d_list)
    y = torch.tensor(y_list, dtype=torch.long)
    snrs = np.array(snr_list, dtype=np.float32)
    del x1d_list, x2d_list, y_list, snr_list
    gc.collect()

    perm = rng.permutation(len(y))
    n_tr = int(0.80 * len(y))
    n_va = int(0.10 * len(y))
    tr_i, va_i, te_i = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    print(f"   Hybrid Dataset Ready: {len(y):,} windows (Train={len(tr_i):,}, Val={len(va_i):,}, Test={len(te_i):,})")
    return (x1d[tr_i], x2d[tr_i], y[tr_i]), (x1d[va_i], x2d[va_i], y[va_i], snrs[va_i]), (x1d[te_i], x2d[te_i], y[te_i], snrs[te_i])


def load_pretrained_if_available(model: nn.Module, ckpt_name: str) -> None:
    for pat in [f"/kaggle/input/**/{ckpt_name}", str(ROOT / "checkpoints" / ckpt_name)]:
        matches = glob.glob(pat, recursive=True)
        if matches:
            ckpt = torch.load(matches[0], map_location="cpu", weights_only=False)
            sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            model.load_state_dict(sd, strict=True)
            print(f"   [Fine-Tune] Loaded {matches[0]}")
            return


def train_cnn(model: nn.Module, ckpt_name: str, tr_x, tr_y, va_x, va_y, save_path: Path, epochs: int = 16, lr: float = 3e-4, bs: int = 256):
    arch = model.__class__.__name__
    load_pretrained_if_available(model, ckpt_name)
    model = model.to(DEVICE)
    if NUM_GPUS > 1:
        model = nn.DataParallel(model)
        bs = bs * NUM_GPUS

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    crit = nn.CrossEntropyLoss(label_smoothing=0.04)
    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tr_loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=bs, shuffle=True, drop_last=True, num_workers=0, pin_memory=use_amp)
    va_loader = DataLoader(TensorDataset(va_x, va_y), batch_size=bs, shuffle=False, num_workers=0, pin_memory=use_amp)

    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in tqdm(tr_loader, desc=f"[{arch}] Ep {ep:02d}/{epochs:02d}", leave=False):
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
        sched.step()

        model.eval()
        preds, targs = [], []
        with torch.no_grad():
            for bx, by in tqdm(va_loader, desc=f"[{arch}] Ep {ep:02d} Val", leave=False, dynamic_ncols=True):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(bx.to(DEVICE, non_blocking=True))
                logits = out[0] if isinstance(out, tuple) else out
                preds.extend(torch.argmax(logits, -1).cpu().numpy())
                targs.extend(by.numpy())
        acc = accuracy_score(targs, preds)
        print(f"   [{arch}] Ep {ep:02d}/{epochs:02d} | Loss={tr_loss/len(tr_y):.4f} | Val Top1={acc*100:.2f}%")
        if acc > best_acc:
            best_acc = acc
            raw = model.module if isinstance(model, nn.DataParallel) else model
            best_state = {k: v.cpu() for k, v in raw.state_dict().items()}

    raw = model.module if isinstance(model, nn.DataParallel) else model
    torch.save({
        "state_dict": best_state,
        "model_architecture": arch,
        "classes": list(MODULATION_CLASSES_V2),
        "locked_classes": list(LOCKED_CLASSES),
        "class_schema_version": CLASS_SCHEMA_VERSION,
        "num_classes": NUM_CLASSES_V2,
        "metrics": {"best_val_top1": float(best_acc), "dataset": "CSPB.ML.2018R2 + Locked10 Synthetic"},
    }, save_path)
    raw.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return raw


def calibrate_and_report(m1d, m2d, va1d, va2d, vay, te1d, te2d, tey, tesnr):
    def get_logits(m, x):
        m.eval()
        outs = []
        with torch.no_grad():
            for bx, in DataLoader(TensorDataset(x), batch_size=256):
                o = m(bx.to(DEVICE))
                outs.append((o[0] if isinstance(o, tuple) else o).cpu())
        return torch.cat(outs, 0)

    vl1, vl2 = get_logits(m1d, va1d), get_logits(m2d, va2d)
    tl1, tl2 = get_logits(m1d, te1d), get_logits(m2d, te2d)
    vyn, tyn = vay.numpy(), tey.numpy()

    best_cfg, best_acc = (0.65, 0.35, 1.0, 1.0), -1.0
    for w1 in [0.5, 0.65, 0.75, 0.85]:
        w2 = round(1.0 - w1, 2)
        for t1 in [1.0, 1.5]:
            for t2 in [1.0, 1.5]:
                p = w1 * F.softmax(vl1 / t1, -1).numpy() + w2 * F.softmax(vl2 / t2, -1).numpy()
                acc = accuracy_score(vyn, np.argmax(p, -1))
                if acc > best_acc:
                    best_acc, best_cfg = acc, (w1, w2, t1, t2)

    w1, w2, t1, t2 = best_cfg
    p_test = w1 * F.softmax(tl1 / t1, -1).numpy() + w2 * F.softmax(tl2 / t2, -1).numpy()
    pred = np.argmax(p_test, -1)
    overall = accuracy_score(tyn, pred) * 100.0
    m10 = tesnr >= 10.0
    acc10 = accuracy_score(tyn[m10], pred[m10]) * 100.0
    print(f"\n[4/4 FUSION HYBRID REPORT] w1={w1}, w2={w2}, T1={t1}, T2={t2} | Overall={overall:.2f}% | SNR>=10dB={acc10:.2f}%")
    for mod in LOCKED_CLASSES:
        cid = CLASS_NAME_TO_ID[mod]
        mask = (tyn == cid)
        acc_c = float((pred[mask] == cid).mean() * 100.0) if mask.any() else 0.0
        print(f"   {mod:<10}: {acc_c:6.2f}% ({int(mask.sum())} samples)")

    with open(OUT_DIR / "fusion_calibration.json", "w") as f:
        json.dump({"weight_1d": w1, "weight_2d": w2, "temperature_1d": t1, "temperature_2d": t2, "test_top1": overall, "test_top1_snr_ge_10db": acc10, "dataset": "CSPB.ML.2018R2 + Locked10"}, f, indent=2)


def main():
    (tr1d, tr2d, try_), (va1d, va2d, vay, _), (te1d, te2d, tey, tesnr) = build_hybrid_dataset(
        num_cspb_batches=28, per_batch_per_class=100, synth_per_class=2800
    )

    print("\nTraining ResNet1DV2 (Dual-GPU + AMP)...")
    m1d = train_cnn(ResNet1DV2(in_channels=2, num_classes=NUM_CLASSES_V2), "astra_resnet1d_v2.pt", tr1d, try_, va1d, vay, OUT_DIR / "astra_resnet1d_v2.pt", epochs=16, lr=3e-4, bs=256)

    print("\nTraining SpectrogramCNN2DV2 (Dual-GPU + AMP)...")
    m2d = train_cnn(SpectrogramCNN2DV2(in_channels=1, num_classes=NUM_CLASSES_V2), "astra_spectrogram_cnn_v2.pt", tr2d, try_, va2d, vay, OUT_DIR / "astra_spectrogram_cnn_v2.pt", epochs=16, lr=3e-4, bs=256)

    calibrate_and_report(m1d, m2d, va1d, va2d, vay, te1d, te2d, tey, tesnr)

    zip_path = OUT_DIR.parent / "astra_cspb_hybrid_checkpoints.zip"
    files_to_zip = [f for f in OUT_DIR.rglob("*") if f.is_file()]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in tqdm(files_to_zip, desc="Bundling ZIP", unit="file"):
            zf.write(f, f.relative_to(OUT_DIR))
    print(f"\n[DONE] {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")
    try:
        from IPython.display import FileLink, display
        if Path("/kaggle/working").exists():
            os.chdir("/kaggle/working")
            display(FileLink("astra_cspb_hybrid_checkpoints.zip"))
    except Exception:
        pass


if __name__ == "__main__":
    main()
