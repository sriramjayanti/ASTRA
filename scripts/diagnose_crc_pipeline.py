"""CRC failure diagnosis for ASTRA's framed recovery pipeline.

Uses a clean synthetic framed QPSK capture with a known 8-byte payload and
CRC-16-CCITT.  Prints expected/received/recalculated CRC, the recovered
bitstream, the aligned BER, the failure stage and the fixed verdict.
No ground truth is passed to the blind pipeline.
"""
from __future__ import annotations

import sys
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_cli.analyze import run_full_pipeline
from astra_synchronization.src.inference import SynchronizationEngine
from astra_demodulation.src.inference import DemodulationEngine
from astra_validation.src.crc import CRCProfile, CRCCalculator, load_crc_profiles, search_crc_candidates
from astra_validation.src.inference import ValidationEngine
from phase2.mentor_demo.r2_benchmark import generate_framed_capture, SAMPLE_RATE_HZ
from phase2.receiver.recovery_pipeline import build_crc16_frame_bits, scan_crc16_frames


def main() -> int:
    payload = b"ASTRA123"
    payload_len = len(payload)
    rng = np.random.default_rng(12345)
    iq, meta = generate_framed_capture("QPSK", 30.0, payload, rng, n_samples=4096, sps=8, fs=SAMPLE_RATE_HZ)
    expected_bits = build_crc16_frame_bits(payload)
    profile = CRCProfile(name="CRC-16-CCITT", width=16, poly=0x1021, init=0xFFFF,
                         refin=False, refout=False, xorout=0x0000)
    expected_crc = CRCCalculator(profile).compute(bytes([payload_len]) + payload)
    print(f"Expected CRC          : 0x{expected_crc:04X} ({meta['crc16']})")
    print(f"Transmitted payload   : {payload.hex()}  ({payload!r})")
    print(f"Transmitted frame bits: {len(expected_bits)} bits [SYNC32][LEN8][PAYLOAD64][CRC16]")

    # 1) Old generic CRC search (fixed frame lengths 64/128/256/512/1024,
    #    offsets 0..7, no polarity handling) — this is what failed before.
    profiles = load_crc_profiles()
    legacy_search = search_crc_candidates(
        expected_bits, profiles, [64, 128, 256, 512, 1024], max_offsets=8
    )
    print("Legacy CRC search on known-good bits:", [(r.profile_name, r.check_state.value, r.passed_frames)
                                                     for r in legacy_search])

    # 2) Actual blind pipeline (no ground truth supplied).
    result = run_full_pipeline(iq_data=iq, sample_rate=float(SAMPLE_RATE_HZ), source_name="clean_qpsk_30db",
                               top_k=8, device="auto", fast_triage=True, max_downstream_seconds=60)
    val = result["stages"]["validation"]
    pay = result["stages"]["payload"]
    final = result["final"]
    print(f"Blind final           : {final}")
    print(f"Blind validation      : {val}")
    print(f"Blind payload         : {pay}")

    # 3) Recover bits with the final blind parameters and compare every stage.
    iq0 = iq - np.mean(iq)
    iq1 = (iq0 / np.sqrt(np.mean(np.abs(iq0) ** 2))).astype(np.complex64)
    sync = SynchronizationEngine().synchronize(iq1, {"modulation": final["modulation"],
                                                      "symbol_rate_hz": final["symbol_rate_hz"]},
                                               sample_rate_hz=float(SAMPLE_RATE_HZ))
    demod = DemodulationEngine().demodulate(sync)
    variants = [demod] + list(getattr(demod, "phase_variants", None) or [])
    chosen = None
    for var in variants[:48]:
        bits = getattr(var, "hard_bits", None)
        if bits is None:
            continue
        fv = scan_crc16_frames(np.asarray(bits, dtype=np.uint8))
        if fv.crc_passed:
            chosen = (np.asarray(bits, dtype=np.uint8), fv)
            break
    if chosen is None:
        print("Recovered CRC         : NOT FOUND by frame scanner")
        return 1
    bits, fv = chosen
    # Align the recovered frame at sync_offset; compare with transmitted frame.
    start = int(fv.sync_offset_bits)
    frame = bits[start:start + len(expected_bits)]
    if fv.inverted_polarity:
        frame = (frame ^ 1).astype(np.uint8)
    n = min(len(frame), len(expected_bits))
    bit_errors = int(np.sum(frame[:n] != expected_bits[:n]))
    ber = bit_errors / n if n else 1.0
    print(f"Recovered bitstream   : {len(bits)} bits; first 32 = {''.join(map(str, bits[:32]))}")
    print(f"Frame sync offset     : {start} bits; inverted={fv.inverted_polarity}; frame length={len(frame)} bits")
    print(f"Received CRC (rx)     : 0x{fv.crc_received:04X}")
    print(f"Recalculated CRC      : 0x{fv.crc_computed:04X}")
    print(f"Payload recovered     : {fv.payload_hex}  ({fv.payload_ascii!r})")
    print(f"Aligned bit errors    : {bit_errors}/{n}; BER={ber:.6f}")
    print(f"CRC verdict           : {'CRC_PASS' if fv.crc_passed else 'CRC_FAIL'}")
    print("First failure before fix: Stage-10 ValidationEngine looked up non-existent "
          "`passed`/`crc_passed` properties (always False) and its CRC search only tried "
          "fixed frame lengths 64/128/256/512/1024 at offsets 0..7 without polarity handling; "
          "the 120-bit [SYNC32][LEN8][PAYLOAD64][CRC16] frame at offset 13 (inverted) was never checked.")
    print("Root cause: validation-result propagation + fixed-width/offset/polarity CRC search; "
          "fast triage also skipped validation and only tested one beam candidate.")
    print("Fix: CRC-first path selection, real sync-framed CRC scan with polarity, phase-variant "
          "validation, correct pass properties, and explicit CRC status propagation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
