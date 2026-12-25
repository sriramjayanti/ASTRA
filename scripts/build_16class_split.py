"""
build_16class_split.py
Creates a frozen, strict group-based (zero-leakage) 70% / 15% / 15% split
for ASTRA's canonical 16-class modulation retraining.

Guarantees:
1. Canonical 16-class ordering matches models/model_manifest.json,
   astra_config/classes.py, and astra_modulation_v2/class_schema.py.
2. Strict group-based stratification by source_id / capture_id (no group
   appears in more than one split).
3. Explicit exclusion of all 300+ unseen blind regression benchmark captures
   (outputs/mentor_demo/benchmark_dataset/blind_manifest.json) checked by
   both capture ID and file SHA-256.
4. Deterministic fixed random seed (default: 20261226).

Usage:
    python scripts/build_16class_split.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_config.classes import MODULATION_CLASSES_V2 as CONFIG_CLASSES
from astra_modulation_v2.class_schema import (
    CLASS_SCHEMA_VERSION,
    MODULATION_CLASSES_V2 as SCHEMA_CLASSES,
    normalize_modulation_name,
)

CANONICAL_16_CLASSES: List[str] = [
    "2-FSK",
    "4-FSK",
    "BPSK",
    "QPSK",
    "8PSK",
    "16PSK",
    "DQPSK",
    "MSK",
    "16QAM",
    "32QAM",
    "64QAM",
    "256QAM",
    "4-ASK",
    "8-ASK",
    "OOK",
    "UNKNOWN",
]

DEFAULT_SOURCE_MANIFEST = ROOT / "datasets" / "ASTRA_MODULATION_V3_AUGMENTED" / "manifest.json"
DEFAULT_BLIND_MANIFEST = ROOT / "outputs" / "mentor_demo" / "benchmark_dataset" / "blind_manifest.json"
DEFAULT_MODEL_MANIFEST = ROOT / "models" / "model_manifest.json"
DEFAULT_OUTPUT_PATH = ROOT / "configs" / "splits" / "astra_16class_split_v1.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_canonical_classes(model_manifest_path: Path) -> List[str]:
    manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    resnet_classes = manifest["models"]["astra_resnet1d_v2"]["classes"]
    cnn_classes = manifest["models"]["astra_spectrogram_cnn_v2"]["classes"]

    checks = {
        "canonical_constant": CANONICAL_16_CLASSES,
        "astra_config.classes": list(CONFIG_CLASSES),
        "astra_modulation_v2.class_schema": list(SCHEMA_CLASSES),
        "model_manifest.astra_resnet1d_v2": list(resnet_classes),
        "model_manifest.astra_spectrogram_cnn_v2": list(cnn_classes),
    }
    for name, cls_list in checks.items():
        if cls_list != CANONICAL_16_CLASSES:
            raise ValueError(
                f"Class order mismatch in {name}: expected {CANONICAL_16_CLASSES}, got {cls_list}"
            )
    return list(CANONICAL_16_CLASSES)


def load_blind_exclusions(blind_manifest_path: Path) -> Tuple[Set[str], Set[str], Dict[str, Any]]:
    data = json.loads(blind_manifest_path.read_text(encoding="utf-8"))
    signal_caps = data.get("captures", [])
    ood_caps = data.get("ood_captures", [])
    all_caps = signal_caps + ood_caps

    excluded_ids: Set[str] = set()
    excluded_sha256: Set[str] = set()
    for cap in all_caps:
        cid = cap.get("capture_id") or cap.get("source_id")
        if cid:
            excluded_ids.add(str(cid))
        digest = cap.get("sha256")
        if digest:
            excluded_sha256.add(str(digest).lower())

    digest_of_set = hashlib.sha256(
        "\n".join(sorted(excluded_sha256)).encode("utf-8")
    ).hexdigest()

    summary = {
        "blind_manifest_path": str(blind_manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "n_signal_captures": len(signal_caps),
        "n_ood_captures": len(ood_caps),
        "n_total_excluded": len(all_caps),
        "excluded_sha256_set_digest": digest_of_set,
        "regression_baseline_note": "93.06% Mod Top-1 @ SNR >= 10 dB (outputs/mentor_demo/r2_benchmark_official.json)",
    }
    return excluded_ids, excluded_sha256, summary


def build_group_stratified_split(
    captures: List[Dict[str, Any]],
    classes: List[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    excluded_ids: Set[str],
    excluded_sha256: Set[str],
    hash_files: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    class_to_idx = {c: i for i, c in enumerate(classes)}

    # Group captures by source_id / capture_id after excluding blind regression captures.
    groups_by_class: Dict[str, Dict[str, List[Dict[str, Any]]]] = {c: defaultdict(list) for c in classes}
    skipped_blind_id = 0
    skipped_blind_sha = 0

    for raw_cap in captures:
        group_id = str(raw_cap.get("source_id") or raw_cap.get("capture_id") or raw_cap.get("iq_path"))
        if group_id in excluded_ids:
            skipped_blind_id += 1
            continue

        iq_path_str = str(raw_cap.get("iq_path", ""))
        file_sha = raw_cap.get("sha256")
        if hash_files and not file_sha and iq_path_str:
            p = Path(iq_path_str)
            if not p.is_absolute():
                p = ROOT / p
            if p.exists():
                file_sha = sha256_file(p)
        if file_sha and str(file_sha).lower() in excluded_sha256:
            skipped_blind_sha += 1
            continue

        mod = normalize_modulation_name(raw_cap.get("modulation") or raw_cap.get("true_modulation") or "UNKNOWN")
        if mod not in class_to_idx:
            raise ValueError(f"Capture {group_id} has non-canonical modulation '{mod}'")

        # Normalize iq_path to repo-relative POSIX path when inside ROOT.
        rel_path = iq_path_str.replace("\\", "/")
        if iq_path_str:
            p = Path(iq_path_str)
            try:
                rel_path = str(p.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
            except ValueError:
                rel_path = str(iq_path_str).replace("\\", "/")

        entry = {
            "group_id": group_id,
            "modulation": mod,
            "class_index": class_to_idx[mod],
            "iq_path": rel_path,
            "sample_rate": raw_cap.get("sample_rate"),
            "symbol_rate": raw_cap.get("symbol_rate"),
            "snr_db": raw_cap.get("snr_db"),
            "cfo_hz": raw_cap.get("cfo_hz"),
            "rolloff": raw_cap.get("rolloff"),
            "n_samples": raw_cap.get("n_samples"),
            "original_split": raw_cap.get("split"),
        }
        if file_sha:
            entry["sha256"] = str(file_sha).lower()
        groups_by_class[mod][group_id].append(entry)

    # Check if any group spans multiple classes (should never happen).
    group_to_class: Dict[str, str] = {}
    for mod, grp_map in groups_by_class.items():
        for gid in grp_map:
            if gid in group_to_class:
                raise ValueError(f"Group ID '{gid}' appears in multiple classes: {group_to_class[gid]} and {mod}")
            group_to_class[gid] = mod

    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []
    split_groups: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    split_hashes: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    per_class_counts: Dict[str, Dict[str, int]] = {}

    for mod in classes:
        gids = sorted(groups_by_class[mod].keys())
        n_groups = len(gids)
        if n_groups == 0:
            per_class_counts[mod] = {"train": 0, "val": 0, "test": 0, "total": 0}
            continue

        perm = list(gids)
        rng.shuffle(perm)

        n_train = int(round(n_groups * train_ratio))
        n_val = int(round(n_groups * val_ratio))
        n_test = n_groups - n_train - n_val

        # Guard against edge cases on tiny classes.
        if n_test < 0:
            n_val += n_test
            n_test = 0

        assignments = (
            [(g, "train") for g in perm[:n_train]]
            + [(g, "val") for g in perm[n_train : n_train + n_val]]
            + [(g, "test") for g in perm[n_train + n_val :]]
        )

        counts = {"train": 0, "val": 0, "test": 0, "total": 0}
        for gid, split_name in assignments:
            split_groups[split_name].add(gid)
            for item in groups_by_class[mod][gid]:
                item_out = dict(item)
                item_out["split"] = split_name
                records.append(item_out)
                if item_out.get("sha256"):
                    split_hashes[split_name].add(item_out["sha256"])
                counts[split_name] += 1
                counts["total"] += 1
        per_class_counts[mod] = counts

    # Strict zero-leakage assertions.
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        g_overlap = split_groups[a] & split_groups[b]
        if g_overlap:
            raise AssertionError(f"Group ID leakage between {a} and {b}: {len(g_overlap)} overlapping IDs")
        h_overlap = split_hashes[a] & split_hashes[b]
        if h_overlap:
            raise AssertionError(f"File SHA-256 leakage between {a} and {b}: {len(h_overlap)} overlapping files")

    for split_name in ("train", "val", "test"):
        id_hit = split_groups[split_name] & excluded_ids
        sha_hit = split_hashes[split_name] & excluded_sha256
        if id_hit or sha_hit:
            raise AssertionError(
                f"Blind regression leakage in {split_name}: id_hits={len(id_hit)}, sha_hits={len(sha_hit)}"
            )

    split_counts = dict(Counter(r["split"] for r in records))
    verification = {
        "zero_group_overlap_verified": True,
        "zero_sha256_overlap_verified": bool(hash_files),
        "zero_blind_benchmark_overlap_verified": True,
        "skipped_blind_by_id": skipped_blind_id,
        "skipped_blind_by_sha256": skipped_blind_sha,
        "split_counts": {
            "train": split_counts.get("train", 0),
            "val": split_counts.get("val", 0),
            "test": split_counts.get("test", 0),
            "total": len(records),
        },
        "per_class_counts": per_class_counts,
    }
    return records, verification


def main() -> int:
    parser = argparse.ArgumentParser(description="Build frozen 16-class group-stratified 70/15/15 split.")
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--blind-manifest", type=Path, default=DEFAULT_BLIND_MANIFEST)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--no-hash", action="store_true", help="Skip computing SHA-256 of IQ files.")
    args = parser.parse_args()

    classes = verify_canonical_classes(args.model_manifest)
    excluded_ids, excluded_sha256, blind_summary = load_blind_exclusions(args.blind_manifest)

    source_data = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    captures = source_data.get("captures", [])
    if not captures:
        raise ValueError(f"No captures found in {args.source_manifest}")

    records, verification = build_group_stratified_split(
        captures=captures,
        classes=classes,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        excluded_ids=excluded_ids,
        excluded_sha256=excluded_sha256,
        hash_files=not args.no_hash,
    )

    out_payload = {
        "schema_version": "astra_16class_split_v1",
        "class_schema_version": CLASS_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        "source_manifest": str(args.source_manifest.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "classes": classes,
        "num_classes": len(classes),
        "blind_regression_exclusion": blind_summary,
        "verification": verification,
        "captures": records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    sc = verification["split_counts"]
    print(f"[OK] Wrote frozen 16-class split: {args.output}")
    print(f"     Classes ({len(classes)}): {', '.join(classes)}")
    print(f"     Split counts: train={sc['train']} | val={sc['val']} | test={sc['test']} | total={sc['total']}")
    print(
        f"     Blind regression excluded: {blind_summary['n_total_excluded']} captures "
        f"({blind_summary['n_signal_captures']} signal + {blind_summary['n_ood_captures']} OOD)"
    )
    print(
        f"     Zero leakage verified: group={verification['zero_group_overlap_verified']}, "
        f"sha256={verification['zero_sha256_overlap_verified']}, "
        f"blind={verification['zero_blind_benchmark_overlap_verified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
