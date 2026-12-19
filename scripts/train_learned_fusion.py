"""
Train ASTRA Stage 3 LearnedFusionMLP on Out-of-Fold (held-out val) features.
Uses multiple non-overlapping 2048-sample windows per held-out capture (split by source_id)
so there is zero leakage from the 1D/2D branch training split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_config.classes import MODULATION_CLASSES_V2, CLASS_TO_IDX_V2, normalize_modulation_name
from astra_fusion.src.inference import ASTRAFusionEngine
from astra_fusion.src.learned_fusion import LearnedFusionMLP


def main() -> int:
    manifest_path = ROOT / "datasets" / "ASTRA_MODULATION_V3_AUGMENTED" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_captures = [c for c in manifest.get("captures", []) if c.get("split") == "val"]
    print(f"[LearnedFusion] Found {len(val_captures)} held-out val captures in V3.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[LearnedFusion] Using device: {device}")
    fusion_engine = ASTRAFusionEngine(mode="weighted_probability", device=device)

    rng = np.random.default_rng(42)
    indices = np.arange(len(val_captures))
    rng.shuffle(indices)
    split_idx = int(0.8 * len(indices))
    train_caps = [val_captures[i] for i in indices[:split_idx]]
    eval_caps = [val_captures[i] for i in indices[split_idx:]]

    def extract_split(caps: List[dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f1_list, f2_list, l1_list, l2_list, y_list = [], [], [], [], []
        offsets = [0, 2048, 4096, 8192]
        for cap in caps:
            iq_path = Path(cap["iq_path"])
            if not iq_path.is_file():
                continue
            raw = np.fromfile(str(iq_path), dtype=np.float32)
            iq = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
            cls_name = normalize_modulation_name(cap["modulation"])
            if cls_name not in CLASS_TO_IDX_V2:
                continue
            y_idx = CLASS_TO_IDX_V2[cls_name]
            for off in offsets:
                if off + 2048 > len(iq):
                    continue
                win = iq[off : off + 2048]
                p1 = fusion_engine.predict_1d_only(win)
                p2 = fusion_engine.predict_2d_only(win)
                f1_list.append(p1.feature_embedding)
                f2_list.append(p2.feature_embedding)
                l1_list.append(p1.logits)
                l2_list.append(p2.logits)
                y_list.append(y_idx)
        return (
            torch.tensor(np.asarray(f1_list, dtype=np.float32)),
            torch.tensor(np.asarray(f2_list, dtype=np.float32)),
            torch.tensor(np.asarray(l1_list, dtype=np.float32)),
            torch.tensor(np.asarray(l2_list, dtype=np.float32)),
            torch.tensor(np.asarray(y_list, dtype=np.int64)),
        )

    print("[1/2] Extracting OOF 1D+2D embeddings & logits...")
    tr_f1, tr_f2, tr_l1, tr_l2, tr_y = extract_split(train_caps)
    va_f1, va_f2, va_l1, va_l2, va_y = extract_split(eval_caps)
    print(f"  Train OOF windows: {len(tr_y)} | Val OOF windows: {len(va_y)}")

    train_loader = DataLoader(TensorDataset(tr_f1, tr_f2, tr_l1, tr_l2, tr_y), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(va_f1, va_f2, va_l1, va_l2, va_y), batch_size=64, shuffle=False)

    num_classes = len(MODULATION_CLASSES_V2)
    mlp = LearnedFusionMLP(
        dim_1d_feature=tr_f1.shape[1],
        dim_2d_feature=tr_f2.shape[1],
        num_classes=num_classes,
        hidden_dims=(256, 128),
        dropout=0.20,
    ).to(device)

    optimizer = torch.optim.AdamW(mlp.parameters(), lr=5e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    out_path = ROOT / "checkpoints" / "astra_learned_fusion.pt"

    print("[2/2] Training LearnedFusionMLP...")
    for epoch in range(1, 26):
        mlp.train()
        for f1, f2, l1, l2, y in train_loader:
            f1, f2, l1, l2, y = f1.to(device), f2.to(device), l1.to(device), l2.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = mlp(f1, f2, l1, l2)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        mlp.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for f1, f2, l1, l2, y in val_loader:
                f1, f2, l1, l2, y = f1.to(device), f2.to(device), l1.to(device), l2.to(device), y.to(device)
                logits, _ = mlp(f1, f2, l1, l2)
                preds = logits.argmax(dim=-1)
                correct += int((preds == y).sum().item())
                total += len(y)
        acc = correct / max(1, total)
        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "model_state_dict": mlp.state_dict(),
                    "classes": list(MODULATION_CLASSES_V2),
                    "dim_1d_feature": int(tr_f1.shape[1]),
                    "dim_2d_feature": int(tr_f2.shape[1]),
                    "hidden_dims": [256, 128],
                    "val_accuracy": round(best_acc, 4),
                },
                str(out_path),
            )

    print(f"[DONE] Best OOF Val Accuracy: {best_acc:.2%} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
