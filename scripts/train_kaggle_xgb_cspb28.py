"""
ASTRA Phase-2 Kaggle Script: XGBoostSymbolRateRanker on ALL 28 CSPB.ML.2018R2 Batches + Synthetic FSK/Continuous Bauds.

- Streams all 28 CSPB.ML.2018R2 batches (deletes each .zip right after RAM load)
- Parses exact 8-byte (<ii) + float32 interleaved .tim layout & T_sym ground-truth symbol rate
- Mixes with synthetic 2-FSK, 4-FSK, PSK, QAM across standard & continuous bauds
- Extracts DSP candidate features in parallel across all CPU cores (ProcessPoolExecutor)
- Trains GPU-accelerated XGBoostSymbolRateRanker (device='cuda', tree_method='hist')
- Saves BOTH symbol_rate_ranker.joblib AND cross-version-safe symbol_rate_xgb.json + FileLink download
"""

from __future__ import annotations

import gc
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import requests
import torch
from sklearn.model_selection import GroupShuffleSplit
from tqdm.auto import tqdm

REPO_URL = "https://github.com/sriramjayanti/ASTRA.git"
if not Path("astra_symbol_rate").exists():
    if not Path("ASTRA").exists():
        os.system(f"git clone --depth 1 {REPO_URL}")
    os.chdir("ASTRA")

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_symbol_rate.src.dataset_builder import build_candidate_dataset_from_signals
from astra_symbol_rate.src.utils import generate_synthetic_signal
from astra_symbol_rate.src.xgboost_ranker import XGBoostSymbolRateRanker

NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
NUM_CPUS = max(1, os.cpu_count() or 2)
OUT_DIR = Path("/kaggle/working/astra_xgb_cspb28") if Path("/kaggle/working").exists() else (ROOT / "checkpoints_xgb_cspb28")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"[ASTRA XGB CSPB-28] GPUs: {NUM_GPUS} | CPUs: {NUM_CPUS} | Out: {OUT_DIR}")

UA = {"User-Agent": "Mozilla/5.0"}
CSPB_META_URL = "https://cyclostationary.blog/wp-content/uploads/2023/09/signal_record_C_2023.txt"
CSPB_BATCH_URL = "https://cyclostationary.blog/wp-content/uploads/2023/09/CSPB.ML_.2018R2_{batch_id}.zip"
CANONICAL_FS = 192000.0


def _extract_chunk(chunk):
    return build_candidate_dataset_from_signals(chunk, tolerance_percent=3.0)


def fetch_cspb_sr_metadata() -> Dict[int, Tuple[str, float, float]]:
    print("[1/4] Downloading CSPB.ML.2018R2 ground-truth symbol rate metadata...")
    r = requests.get(CSPB_META_URL, headers=UA, timeout=30)
    r.raise_for_status()
    meta: Dict[int, Tuple[str, float, float]] = {}
    for line in r.text.splitlines():
        parts = line.split()
        if len(parts) >= 8:
            sig_id = int(parts[0])
            mod = parts[1].upper()
            t_sym = float(parts[2])
            snr_db = float(parts[7])
            if t_sym > 0:
                meta[sig_id] = (mod, t_sym, snr_db)
    print(f"   Parsed {len(meta):,} Spooner ground-truth records!")
    return meta


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    meta = fetch_cspb_sr_metadata()

    signals_data = []
    tmp_zip = Path("/tmp/cspb_sr_batch.zip") if Path("/tmp").exists() else Path("cspb_sr_batch.zip")
    per_batch_limit = 60  # 60 x 28 batches = 1,680 real Spooner signals across ALL 28 batches

    print(f"[2/4] Streaming ALL 28 CSPB.ML.2018R2 batches ({per_batch_limit}/batch, auto-deleting each zip)...")
    for b in tqdm(range(1, 29), desc="CSPB-28 Batches", unit="batch", dynamic_ncols=True):
        url = CSPB_BATCH_URL.format(batch_id=b)
        with requests.get(url, headers=UA, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total_b = int(resp.headers.get("Content-Length", 0))
            with open(tmp_zip, "wb") as f, tqdm(total=total_b, unit="B", unit_scale=True, desc=f"Downloading Batch {b}/28", leave=False) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            names = [n for n in zf.namelist() if n.endswith(".tim")]
            rng.shuffle(names)
            taken = 0
            for fname in tqdm(names[:per_batch_limit * 2], desc=f"Parsing Batch {b}/28", unit="sig", leave=False):
                if taken >= per_batch_limit:
                    break
                m = re.search(r"(\d+)", Path(fname).stem)
                if not m:
                    continue
                sig_id = int(m.group(1))
                if sig_id not in meta:
                    continue
                mod, t_sym, snr_db = meta[sig_id]
                raw = zf.read(fname)
                if len(raw) < 8 + 4096 * 8:
                    continue
                arr = np.frombuffer(raw[8:], dtype=np.float32)
                iq_full = (arr[0::2] + 1j * arr[1::2]).astype(np.complex64)
                st = int(rng.integers(0, len(iq_full) - 4096 + 1))
                iq_win = iq_full[st:st + 4096]
                true_rate = CANONICAL_FS / t_sym
                signals_data.append((iq_win, {
                    "signal_id": f"cspb_{sig_id}",
                    "mod_type": mod,
                    "sample_rate_hz": CANONICAL_FS,
                    "true_symbol_rate_hz": true_rate,
                    "snr_db": snr_db,
                }))
                taken += 1

        tmp_zip.unlink(missing_ok=True)
        gc.collect()

    print(f"   Ingested {len(signals_data):,} real CSPB.ML.2018R2 signals across all 28 batches!")

    # Add 600 synthetic FSK + continuous-baud bursts
    mods = ["2-FSK", "4-FSK", "BPSK", "QPSK", "8PSK", "16-QAM"]
    std_rates = [1200, 2400, 4800, 7350, 9600, 10000, 14200, 19200, 25000, 38400]
    for i in tqdm(range(600), desc="[3/4] Synthesizing FSK & Continuous Bauds", unit="sig", dynamic_ncols=True):
        mod = mods[i % len(mods)]
        rate = float(np.round(rng.uniform(1500.0, 36000.0), 1)) if i % 3 == 0 else float(std_rates[(i // len(mods)) % len(std_rates)])
        fs = float(rng.choice([96000.0, 192000.0, 200000.0, 384000.0]))
        while fs / rate < 3.0:
            fs *= 2.0
        iq, s_meta = generate_synthetic_signal(
            mod_type=mod, symbol_rate_hz=rate, sample_rate_hz=fs, num_symbols=512,
            snr_db=float(rng.choice([-2.0, 2.0, 6.0, 10.0, 15.0, 20.0])),
            cfo_hz=float(rng.uniform(-1500.0, 1500.0)), seed=500 + i,
        )
        s_meta["signal_id"] = f"synth_{i:04d}"
        s_meta["true_symbol_rate_hz"] = rate
        signals_data.append((iq, s_meta))

    print(f"[4/4] Extracting DSP candidate features across {NUM_CPUS} CPU cores ({len(signals_data):,} total signals)...")
    chunk_size = max(50, (len(signals_data) + NUM_CPUS - 1) // NUM_CPUS)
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

    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups=groups))
    xgb_cfg = {"tree_method": "hist", "device": "cuda"} if NUM_GPUS >= 1 else {"tree_method": "hist", "n_jobs": NUM_CPUS}
    ranker = XGBoostSymbolRateRanker(
        n_estimators=500, max_depth=6, learning_rate=0.05,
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

    ranker.save(str(OUT_DIR / "symbol_rate_ranker.joblib"))
    ranker.model.get_booster().save_model(str(OUT_DIR / "symbol_rate_xgb.json"))
    print(
        f"\n[DONE XGB CSPB-28] {time.time() - t0:.1f}s | Candidate Recall={avg_recall:.2%} | "
        f"Val Top-1={top1_hits}/{total_g} ({(top1_hits / max(total_g, 1)) * 100:.2f}%)"
    )

    zip_path = OUT_DIR.parent / "astra_xgb_cspb28.zip"
    files_to_zip = [f for f in OUT_DIR.rglob("*") if f.is_file()]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in tqdm(files_to_zip, desc="Bundling ZIP", unit="file"):
            zf.write(f, f.relative_to(OUT_DIR))
    print(f"Saved: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")
    try:
        from IPython.display import FileLink, display
        if Path("/kaggle/working").exists():
            os.chdir("/kaggle/working")
            display(FileLink("astra_xgb_cspb28.zip"))
    except Exception:
        pass


if __name__ == "__main__":
    main()
