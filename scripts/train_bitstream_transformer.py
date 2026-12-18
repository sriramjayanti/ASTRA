"""
Train ASTRA Stage 13 Bitstream Structure Model (1D CNN + Transformer).
1. Runs tiny-overfit sanity check via run_tiny_overfit_test().
2. Generates framed bitstream train/val datasets via create_synthetic_dataset().
3. Trains ASTRABitstreamCNNTransformer and saves checkpoints/bitstream_transformer/best_model.pth.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_bitstream_transformer.src.models import ASTRABitstreamCNNTransformer
from astra_bitstream_transformer.src.dataset import create_synthetic_dataset
from astra_bitstream_transformer.src.train import run_tiny_overfit_test, train_bitstream_model


def main() -> int:
    cfg_path = ROOT / "astra_bitstream_transformer" / "configs" / "model_config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f) or {}

    m_conf = full_cfg.get("model", {})
    cnn_conf = m_conf.get("cnn", {})
    trans_conf = m_conf.get("transformer", {})
    train_conf = dict(full_cfg.get("training", {}))
    train_conf["epochs"] = 10
    train_conf["batch_size"] = 8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BitstreamTransformer] Using device: {device}")

    def build_model() -> ASTRABitstreamCNNTransformer:
        return ASTRABitstreamCNNTransformer(
            in_channels=m_conf.get("input_channels", 6),
            cnn_channels=cnn_conf.get("channels", [64, 128, 256]),
            cnn_kernel_size=cnn_conf.get("kernel_size", 7),
            cnn_residual_blocks=cnn_conf.get("residual_blocks_per_stage", 2),
            d_model=trans_conf.get("d_model", 256),
            num_heads=trans_conf.get("num_heads", 8),
            num_layers=trans_conf.get("num_layers", 4),
            dim_feedforward=trans_conf.get("dim_feedforward", 1024),
            num_classes=m_conf.get("output", {}).get("num_classes", 6),
            enable_frame_head=m_conf.get("output", {}).get("enable_frame_head", True),
            dropout=trans_conf.get("dropout", 0.1),
        ).to(device)

    win_len = int(train_conf.get("window_length", 2048))
    overlap = float(train_conf.get("overlap_fraction", 0.5))
    batch_size = int(train_conf.get("batch_size", 16))

    # 1. Tiny-overfit verification
    print("[1/3] Running tiny-overfit verification...")
    tiny_ds = create_synthetic_dataset(num_streams=4, window_length=win_len, overlap_fraction=overlap, seed=7)
    tiny_loader = DataLoader(tiny_ds, batch_size=min(4, len(tiny_ds)), shuffle=True)
    tiny_model = build_model()
    overfit_ok = run_tiny_overfit_test(tiny_model, tiny_loader, device=device, num_steps=60, lr=0.001)
    print(f"  Tiny-overfit passed: {overfit_ok}")
    if not overfit_ok:
        raise RuntimeError("Tiny-overfit verification failed; aborting training.")

    # 2. Generate framed bitstream datasets
    print("[2/3] Generating framed bitstream train & validation datasets...")
    train_ds = create_synthetic_dataset(num_streams=120, window_length=win_len, overlap_fraction=overlap, seed=42)
    val_ds = create_synthetic_dataset(num_streams=30, window_length=win_len, overlap_fraction=overlap, seed=1042)
    print(f"  Train windows: {len(train_ds)} | Val windows: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # 3. Train and save best checkpoint
    print("[3/3] Training ASTRABitstreamCNNTransformer...")
    model = build_model()
    ckpt_dir = str(ROOT / "checkpoints" / "bitstream_transformer")
    result = train_bitstream_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_conf,
        checkpoint_dir=ckpt_dir,
        device=device,
    )

    metrics_path = Path(ckpt_dir) / "training_metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[DONE] Best Macro-F1: {result['best_macro_f1']:.4f} -> {result['best_checkpoint_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
