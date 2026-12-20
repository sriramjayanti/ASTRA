"""Generate 50 blind WAV captures for GUI / R3-Batch-50 testing.

Constraints (same generator + frame format as the R2 benchmark):
  * 9 benchmark modulations: BPSK, QPSK, 8PSK, 2-FSK, 4-FSK, MSK, 16QAM, OOK, 4-ASK
  * 192 kHz sample rate, 4096 complex samples, 8-byte independent payloads
  * frame = [SYNC 0x1ACFFC1D 32b][LEN 8b][PAYLOAD 64b][CRC-16-CCITT 16b], repeated
  * SPS drawn from the benchmark's feasible SPS set so >=2 full frames fit
  * SNR drawn from the allowed R2 levels, using the decodable 12/15/20 dB subset
  * real RRC/channel impairments (CFO, phase, multipath, IQ imbalance, AWGN)

Blind inputs are WAV-only (stereo I/Q, int16) in ``blind/``.  All labels
(modulation, SNR, payload, CRC, SPS, baud, channel) live in the *separate*
``ground_truth/`` directory and are never placed beside the WAVs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase2.mentor_demo.r2_benchmark import (  # noqa: E402
    R2Config,
    SAMPLE_RATE_HZ,
    feasible_sps,
    generate_framed_capture,
    select_benchmark_modulations,
)


def _to_wav(path: Path, iq: np.ndarray, fs: float) -> None:
    """Write stereo int16 WAV: channel 0 = I, channel 1 = Q (Astra's WAV loader)."""
    peak = float(np.max(np.abs(iq))) or 1.0
    iq_n = np.asarray(iq, dtype=np.complex64) / peak * 0.98
    stereo = np.stack([np.real(iq_n), np.imag(iq_n)], axis=1)
    pcm = np.clip(stereo, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    wavfile.write(str(path), int(round(fs)), pcm)


def main() -> int:
    out = ROOT / "outputs" / "gui_test_50"
    blind = out / "blind"
    truth = out / "ground_truth"
    blind.mkdir(parents=True, exist_ok=True)
    truth.mkdir(parents=True, exist_ok=True)
    for f in blind.glob("sig_*.wav"):
        f.unlink()

    mods = select_benchmark_modulations()["selected_modulations"]
    assert mods == ["BPSK", "QPSK", "8PSK", "2-FSK", "4-FSK", "MSK", "16QAM", "OOK", "4-ASK"], mods
    cfg = R2Config()
    rng = np.random.default_rng(20261220)

    # 50 captures: spread evenly over the 9 modulations, SNR 12/15/20 dB subset.
    mod_plan = [mods[i % len(mods)] for i in range(50)]
    # Vary SNR across every modulation (a plain 3-cycle would lock each mod to
    # one SNR because 9 and 3 share the same phase).
    snr_plan = [[12.0, 15.0, 20.0][(i + (i // 9)) % 3] for i in range(50)]
    rows = []
    used_payloads = set()
    for i, (mod, snr) in enumerate(zip(mod_plan, snr_plan), start=1):
        # unique independent 8-byte ASCII payload
        while True:
            payload = bytes(int(x) for x in rng.integers(48, 122, size=8, dtype=np.int64).tolist())
            if payload not in used_payloads:
                used_payloads.add(payload)
                break
        sps_choices = feasible_sps(mod, cfg)
        if not sps_choices:
            raise RuntimeError(f"No feasible SPS for {mod}")
        sps = int(rng.choice(sps_choices))
        iq, meta = generate_framed_capture(
            mod, snr, payload, rng, n_samples=int(cfg.n_samples), sps=sps,
            fs=float(SAMPLE_RATE_HZ), payload_len=int(cfg.payload_len),
        )
        fname = f"sig_{i:03d}.wav"
        path = blind / fname
        _to_wav(path, iq, float(SAMPLE_RATE_HZ))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        crc_hex = str(meta["crc16"])
        rows.append({
            "capture_id": f"sig_{i:03d}",
            "filename": fname,
            "modulation": mod,
            "family": meta.get("family", ""),
            "snr_db": float(snr),
            "sps": int(sps),
            "symbol_rate_hz": float(meta["symbol_rate_hz"]),
            "payload_len": int(cfg.payload_len),
            "payload_hex": bytes(payload).hex(),
            "payload_ascii": payload.decode("ascii", errors="replace"),
            "crc16": crc_hex,
            "frame_bits": int(meta["frame_bits"]),
            "sample_rate_hz": float(SAMPLE_RATE_HZ),
            "n_samples": int(cfg.n_samples),
            "timing_offset_samples": int(meta.get("timing_offset_samples", -1)),
            "channel": {k: meta.get(k) for k in ("cfo_hz", "cfo_norm", "snr_db", "multipath", "iq_imbalance", "phase_rad") if k in meta},
            "sha256": digest,
        })

    (truth / "ground_truth.json").write_text(json.dumps({
        "schema": "astra_gui_test_50_v1",
        "count": len(rows),
        "blind_dir": "blind",
        "constraints": {
            "modulations": mods,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "n_samples": int(cfg.n_samples),
            "payload_len": int(cfg.payload_len),
            "frame": "[SYNC 0x1ACFFC1D 32b][LEN 8b][PAYLOAD 64b][CRC-16-CCITT 16b]",
            "snr_levels_db": sorted(set(snr_plan)),
            "sps_set": sorted(set(r["sps"] for r in rows)),
            "generator": "phase2.mentor_demo.r2_benchmark.generate_framed_capture",
        },
        "captures": rows,
    }, indent=2), encoding="utf-8")

    with (truth / "ground_truth.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["capture_id", "filename", "modulation", "family", "snr_db", "sps", "symbol_rate_hz",
                  "payload_len", "payload_hex", "payload_ascii", "crc16", "frame_bits",
                  "sample_rate_hz", "n_samples", "timing_offset_samples", "sha256"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})

    (out / "README.md").write_text(
        "# ASTRA GUI test set — 50 blind signals\n\n"
        "- `blind/` contains **only** `sig_001.wav` … `sig_050.wav` (stereo I/Q, int16, 192 kHz). "
        "Use this folder in R1 Open Capture or R3 Batch-50.\n"
        "- `ground_truth/` is deliberately separate. It holds modulation, SNR, payload, CRC, SPS, "
        "baud, frame length, timing offset, channel values and SHA-256 for each capture. Do not copy "
        "it into `blind/`.\n"
        "- 9 benchmark modulations, 8-byte payloads, 120-bit framed packets, SPS from the feasible "
        "benchmark set, SNR 12/15/20 dB, 50 captures.\n"
        "- WAV filenames are anonymous; no modulation/SNR/payload metadata is embedded or sidecarred "
        "inside `blind/`.\n",
        encoding="utf-8",
    )

    print("wrote", len(rows), "WAV captures to", blind)
    print("modulations:", dict(Counter(r["modulation"] for r in rows)))
    print("snr:", dict(Counter(r["snr_db"] for r in rows)))
    print("sps:", dict(Counter(r["sps"] for r in rows)))
    print("blind files:", len(list(blind.glob("*.wav"))), "| meta files in blind:", [p.name for p in blind.iterdir() if p.suffix != ".wav"])
    print("ground truth:", truth / "ground_truth.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
