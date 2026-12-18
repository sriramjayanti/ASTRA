"""
Train & calibrate ASTRA Stage 11 Pipeline Scorer (XGBoost + IsotonicRegression)
cleanly under scikit-learn 1.8.0 + xgboost 3.4.1.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_pipeline_scorer.src.checkpoint import save_pipeline_model_package
from astra_pipeline_scorer.src.dataset_builder import PipelineDatasetBuilder
from astra_pipeline_scorer.src.evaluation import evaluate_pipeline_model
from astra_pipeline_scorer.src.training import train_pipeline_scorer
from astra_pipeline_scorer.src.utils import generate_synthetic_candidate_tree


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    mods = ["BPSK", "QPSK", "8PSK", "2-FSK", "4-FSK", "MSK", "16QAM", "OOK", "4-ASK"]
    rates = [1200.0, 2400.0, 4800.0, 9600.0, 14200.0, 19200.0, 25000.0]
    interleavers = ["block", "convolutional", "helical"]
    fecs = ["convolutional", "reed_solomon", "ldpc"]

    all_cands = []
    num_signals = 1200
    for i in range(num_signals):
        cands, _ = generate_synthetic_candidate_tree(
            signal_id=f"pipe_{i:04d}",
            true_modulation=mods[i % len(mods)],
            true_symbol_rate_hz=float(rates[(i // len(mods)) % len(rates)]),
            true_interleaver=interleavers[i % len(interleavers)],
            true_fec=fecs[i % len(fecs)],
            snr_db=float(rng.uniform(-2.0, 22.0)),
            num_competing_candidates=12,
            seed=2000 + i,
        )
        all_cands.extend(cands)

    builder = PipelineDatasetBuilder()
    ds = builder.build_dataset(all_cands, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

    X_train, y_train = ds["X_train"], ds["y_train"]
    X_val, y_val = ds["X_val"], ds["y_val"]
    X_test, y_test = ds["X_test"], ds["y_test"]
    val_ids = [m["signal_id"] for m in ds["val_meta"]]
    test_ids = [m["signal_id"] for m in ds["test_meta"]]
    train_ids = [m["signal_id"] for m in ds["train_meta"]]

    model, calibrator, val_report, meta = train_pipeline_scorer(
        X_train, y_train, X_val, y_val,
        train_signal_ids=train_ids,
        val_signal_ids=val_ids,
        config={
            "xgboost": {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05},
            "calibration": {"method": "isotonic"},
        },
    )

    raw_test = model.predict_proba(X_test)[:, 1]
    cal_test = calibrator.calibrate(raw_test)
    test_report = evaluate_pipeline_model(test_ids, raw_test, y_test, cal_test)

    save_dir = str(ROOT / "checkpoints" / "pipeline_scorer_xgb")
    save_pipeline_model_package(model, calibrator, save_dir, metadata={**meta, "model_version": "astra_pipeline_xgb_v2"})

    print(f"[DONE Pipeline Scorer] {time.time() - t0:.1f}s | Signals={num_signals} | Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
    print(f"   Val  Report: {val_report}")
    print(f"   Test Report: {test_report}")


if __name__ == "__main__":
    main()
