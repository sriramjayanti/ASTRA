"""
ASTRA Phase-2 Kaggle Script: Parallel CPU DSP + Dual-GPU XGBoost & BitstreamStructureModel.

Trains:
  1. XGBoostSymbolRateRanker (symbol_rate_ranker.joblib)
     - Parallel multi-core CPU DSP candidate extraction (ProcessPoolExecutor)
     - GPU-accelerated XGBoost (device='cuda', tree_method='hist')
  2. BitstreamStructureModel (bitstream_transformer/best_model.pt)
     - Dual-GPU nn.DataParallel + PyTorch AMP fp16

Outputs:
  /kaggle/working/astra_phase2_xgb_bitstream.zip (+ clickable Kaggle download links)
"""

from __future__ import annotations

import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from tqdm.auto import tqdm

REPO_URL = "https://github.com/sriramjayanti/ASTRA.git"
if not (Path("astra_symbol_rate").exists() and Path("astra_bitstream_transformer").exists()):
    if not Path("ASTRA").exists():
        os.system(f"git clone --depth 1 {REPO_URL}")
    os.chdir("ASTRA")

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_symbol_rate.src.dataset_builder import build_candidate_dataset_from_signals
from astra_symbol_rate.src.utils import generate_synthetic_signal
from astra_symbol_rate.src.xgboost_ranker import XGBoostSymbolRateRanker
from astra_bitstream_transformer.src.models import ASTRABitstreamCNNTransformer
from astra_bitstream_transformer.src.dataset import BitstreamStructureDataset
from astra_bitstream_transformer.src.utils import generate_annotated_synthetic_stream

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count() if DEVICE.type == "cuda" else 0
NUM_CPUS = max(1, os.cpu_count() or 2)
OUT_DIR = Path("/kaggle/working/astra_xgb_bitstream") if Path("/kaggle/working").exists() else (ROOT / "checkpoints_kaggle_xgb_bt")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"[ASTRA KAGGLE] Device: {DEVICE} | GPUs: {NUM_GPUS} | CPUs: {NUM_CPUS} | Out: {OUT_DIR}")


def _extract_chunk(chunk):
    return build_candidate_dataset_from_signals(chunk, tolerance_percent=3.0)


def train_symbol_rate_xgb(num_signals: int = 1200, seed: int = 123):
    print(f"\n[1/2] Generating {num_signals:,} bursts & extracting DSP features across {NUM_CPUS} CPU cores...")
    t0 = time.time()
    rng = np.random.default_rng(seed)
    mods = ["2-FSK", "4-FSK", "BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM"]
    std_rates = [1200, 2400, 4800, 7350, 9600, 10000, 14200, 19200, 25000, 38400]

    signals_data = []
    for i in tqdm(range(num_signals), desc="Synthesizing SR Bursts", unit="sig", dynamic_ncols=True):
        mod = mods[i % len(mods)]
        rate = float(np.round(rng.uniform(1500.0, 36000.0), 1)) if i % 4 == 0 else float(std_rates[(i // len(mods)) % len(std_rates)])
        fs = float(rng.choice([96000.0, 192000.0, 200000.0, 384000.0]))
        while fs / rate < 3.0:
            fs *= 2.0
        iq, meta = generate_synthetic_signal(
            mod_type=mod, symbol_rate_hz=rate, sample_rate_hz=fs, num_symbols=512,
            snr_db=float(rng.choice([-2.0, 2.0, 6.0, 10.0, 15.0, 20.0])),
            cfo_hz=float(rng.uniform(-1500.0, 1500.0)), seed=500 + i,
        )
        meta["signal_id"] = f"sr_{i:05d}"
        meta["true_symbol_rate_hz"] = rate
        signals_data.append((iq, meta))

    chunk_size = max(50, math.ceil(len(signals_data) / NUM_CPUS)) if "math" in globals() else max(50, (len(signals_data) + NUM_CPUS - 1) // NUM_CPUS)
    chunks = [signals_data[i:i + chunk_size] for i in range(0, len(signals_data), chunk_size)]

    X_parts, y_parts, g_parts, recalls = [], [], [], []
    with ProcessPoolExecutor(max_workers=NUM_CPUS) as ex:
        futs = [ex.submit(_extract_chunk, c) for c in chunks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Parallel DSP Extraction", unit="chunk", dynamic_ncols=True):
            part = fut.result()
            X_parts.append(part["X"])
            y_parts.append(part["y"])
            g_parts.append(part["groups"])
            recalls.append(part["candidate_recall"])

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    groups = np.concatenate(g_parts, axis=0)
    avg_recall = float(np.mean(recalls))

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, va = next(gss.split(X, y, groups=groups))

    xgb_cfg = {"tree_method": "hist", "device": "cuda"} if NUM_GPUS >= 1 else {"tree_method": "hist", "n_jobs": NUM_CPUS}
    ranker = XGBoostSymbolRateRanker(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, config=xgb_cfg,
    )
    ranker.fit(X[tr], y[tr], eval_set=(X[va], y[va]), verbose=False)

    val_probs = ranker.predict_proba(X[va])
    val_groups, val_y = groups[va], y[va]
    top1_hits, total_g = 0, 0
    for gid in np.unique(val_groups):
        m = (val_groups == gid)
        if val_y[m].sum() == 0:
            continue
        if val_y[m][int(np.argmax(val_probs[m]))] == 1:
            top1_hits += 1
        total_g += 1

    xgb_path = OUT_DIR / "symbol_rate_ranker.joblib"
    ranker.save(str(xgb_path))
    print(
        f"   [DONE XGB] {time.time() - t0:.1f}s | Recall={avg_recall:.2%} | "
        f"Val Top-1={top1_hits}/{total_g} ({(top1_hits / max(total_g, 1)) * 100:.2f}%)"
    )


def train_bitstream_transformer(num_streams: int = 1600, epochs: int = 15, seed: int = 99):
    print(f"\n[2/2] Training BitstreamStructureModel ({num_streams:,} streams | GPUs={NUM_GPUS} DataParallel + AMP)...")
    t0 = time.time()
    rng = np.random.default_rng(seed)
    wins, masks, lbls = [], [], []
    seq_len = 1024

    for i in tqdm(range(num_streams), desc="Synthesizing Bitstreams", unit="seq", dynamic_ncols=True):
        _, ch, lb, _ = generate_annotated_synthetic_stream(
            frame_length=int(rng.choice([256, 512])),
            num_frames=4,
            sync_word_hex=str(rng.choice(["EB90", "1ACFFC1D"])),
            header_length=32,
            crc_length=16,
            padding_length=int(rng.choice([0, 16, 32])),
            prefix_noise_bits=int(rng.integers(0, 96)),
            ber=float(rng.choice([0.0, 0.005, 0.01, 0.02, 0.03])),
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

    wins = np.array(wins, np.float32)
    masks = np.array(masks, bool)
    lbls = np.array(lbls, np.int64)

    n_tr = int(0.85 * len(wins))
    bs = 128 * max(1, NUM_GPUS)
    tr_loader = DataLoader(BitstreamStructureDataset(wins[:n_tr], masks[:n_tr], lbls[:n_tr]), batch_size=bs, shuffle=True, num_workers=0, pin_memory=(NUM_GPUS > 0))
    va_loader = DataLoader(BitstreamStructureDataset(wins[n_tr:], masks[n_tr:], lbls[n_tr:]), batch_size=bs, shuffle=False, num_workers=0, pin_memory=(NUM_GPUS > 0))

    base_model = ASTRABitstreamCNNTransformer().to(DEVICE)
    model = nn.DataParallel(base_model) if NUM_GPUS > 1 else base_model
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    bt_dir = OUT_DIR / "bitstream_transformer"
    bt_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in tr_loader:
            x = batch["channels"].to(DEVICE, non_blocking=True)
            m = batch["padding_mask"].to(DEVICE, non_blocking=True)
            y = batch["labels"].to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x, padding_mask=m)
                logits = out["sequence_logits"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)
                loss = crit(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item()
        sched.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in va_loader:
                x = batch["channels"].to(DEVICE, non_blocking=True)
                m = batch["padding_mask"].to(DEVICE, non_blocking=True)
                y = batch["labels"].to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(x, padding_mask=m)
                    logits = out["sequence_logits"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)
                preds = logits.argmax(-1)
                valid = (y != -100)
                correct += int((preds[valid] == y[valid]).sum().item())
                total += int(valid.sum().item())
        val_acc = correct / max(total, 1)
        print(f"   [Bitstream] Ep {ep:02d}/{epochs:02d} | Loss={tr_loss/max(len(tr_loader),1):.4f} | Val Token Acc={val_acc*100:.2f}%")
        if val_acc > best_acc:
            best_acc = val_acc
            raw = model.module if isinstance(model, nn.DataParallel) else model
            torch.save({"state_dict": {k: v.cpu() for k, v in raw.state_dict().items()}, "val_token_acc": best_acc}, bt_dir / "best_model.pt")

    print(f"   [DONE Bitstream] {time.time() - t0:.1f}s | Best Val Token Acc={best_acc*100:.2f}%")


def main():
    train_symbol_rate_xgb(num_signals=1200)
    train_bitstream_transformer(num_streams=1600, epochs=15)

    zip_path = OUT_DIR.parent / "astra_phase2_xgb_bitstream.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in OUT_DIR.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(OUT_DIR))

    print(f"\n[DONE] Bundled XGBoost + Bitstream checkpoints to: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")
    try:
        from IPython.display import FileLink, display
        if Path("/kaggle/working").exists():
            os.chdir("/kaggle/working")
            display(FileLink("astra_phase2_xgb_bitstream.zip"))
            display(FileLink("astra_xgb_bitstream/symbol_rate_ranker.joblib"))
        else:
            display(FileLink(str(zip_path)))
    except Exception:
        pass


if __name__ == "__main__":
    main()
