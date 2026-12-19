"""CRC validation regression tests (known-good, corrupted, no-frame, blind)."""
import numpy as np

from astra_cli.analyze import run_full_pipeline
from astra_validation.src.crc import load_crc_profiles, search_crc_candidates
from astra_validation.src.inference import ValidationEngine
from phase2.mentor_demo.r2_benchmark import generate_framed_capture, SAMPLE_RATE_HZ
from phase2.receiver.recovery_pipeline import build_crc16_frame_bits, scan_crc16_frames


def test_known_frame_and_corruption_statuses():
    payload = b"ASTRA123"
    bits = build_crc16_frame_bits(payload)
    good = scan_crc16_frames(bits)
    assert good.sync_found and good.crc_passed
    assert good.payload_bytes == payload
    assert good.crc_received == good.crc_computed

    # The old fixed-size generic search (64/128/256/512/1024 at offsets 0..7)
    # could never see this 120-bit frame; keep this regression assertion.
    legacy = search_crc_candidates(bits, load_crc_profiles(), [64, 128, 256, 512, 1024], max_offsets=8)
    assert not any(r.check_state.value == "PASS" for r in legacy)

    # The validation engine must now report the real CRC verdict.
    v_good = ValidationEngine().validate({"decoded_hard_bits": bits})
    assert v_good.crc_passed is True and v_good.passed is True

    bad_bits = bits.copy()
    bad_bits[60] ^= 1  # flip one payload bit; CRC must fail, sync must still be found
    bad = scan_crc16_frames(bad_bits)
    assert bad.sync_found and not bad.crc_passed
    assert bad.crc_received != bad.crc_computed
    v_bad = ValidationEngine().validate({"decoded_hard_bits": bad_bits})
    assert v_bad.crc_passed is False

    noise = np.random.default_rng(7).integers(0, 2, 512, dtype=np.uint8)
    nf = scan_crc16_frames(noise)
    assert nf.crc_passed is False
    assert nf.sync_found is False or nf.crc_passed is False


def test_blind_clean_qpsk_recovers_known_payload_and_crc():
    payload = b"ASTRA123"
    iq, meta = generate_framed_capture(
        "QPSK", 30.0, payload, np.random.default_rng(12345),
        n_samples=4096, sps=8, fs=SAMPLE_RATE_HZ,
    )
    result = run_full_pipeline(
        iq_data=iq, sample_rate=float(SAMPLE_RATE_HZ), source_name="crc_regression_qpsk",
        top_k=8, device="auto", fast_triage=True, max_downstream_seconds=60,
    )
    val = result["stages"]["validation"]
    assert val["crc_status"] == "CRC_PASS"
    assert val["crc_valid"] is True
    assert val["passed"] is True
    assert result["stages"]["payload"]["hex_preview"] == payload.hex()
    assert result["final"]["modulation"] == "QPSK"
    assert result["final"]["status"] == "VERIFIED"
