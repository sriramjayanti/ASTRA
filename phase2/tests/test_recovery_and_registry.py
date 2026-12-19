"""Controlled diagnostic & blind integration tests for Registry, CRC-16 Framing, and UnifiedRecoveryPipeline."""

from __future__ import annotations

import numpy as np

from astra_synthetic.modulation import BUILTIN_MODULATION_PROFILES, ModulationGenerator
from phase2.modulation_registry import ModulationCapabilityRegistry
from phase2.receiver import (
    UnifiedRecoveryPipeline,
    build_crc16_frame_bits,
    scan_crc16_frames,
)


def _modulate_framed_capture(profile_key: str, payload: bytes, snr_db: float = 18.0, cfo_hz: float = 250.0, fs: float = 192000.0, sps: int = 8, seed: int = 42) -> np.ndarray:
    from scipy.signal import upfirdn
    from astra_synthetic.modulation import root_raised_cosine_filter

    rng = np.random.default_rng(seed)
    frame_bits = build_crc16_frame_bits(payload)
    pad = rng.integers(0, 2, size=64, dtype=np.uint8)
    bits = np.concatenate([pad, frame_bits, pad, frame_bits, pad, frame_bits, pad]).astype(np.uint8)

    if profile_key.startswith("bpsk"):
        syms = (1.0 - 2.0 * bits.astype(np.float64)).astype(np.complex128)
    elif profile_key.startswith("qpsk"):
        pairs = bits[: (len(bits) // 2) * 2].reshape(-1, 2)
        syms = ((1.0 - 2.0 * pairs[:, 0]) + 1j * (1.0 - 2.0 * pairs[:, 1])) / np.sqrt(2.0)
    else:
        raise ValueError(f"Unsupported test helper profile: {profile_key}")

    taps = root_raised_cosine_filter(beta=0.35, span_symbols=8, sps=sps)
    iq = upfirdn(taps, syms, up=sps).astype(np.complex64)
    # Apply CFO + phase offset + AWGN
    t = np.arange(len(iq), dtype=np.float64) / fs
    iq = iq * np.exp(1j * (2.0 * np.pi * cfo_hz * t + 0.45)).astype(np.complex64)
    sig_pwr = float(np.mean(np.abs(iq) ** 2)) + 1e-12
    noise_pwr = sig_pwr / (10.0 ** (snr_db / 10.0))
    noise = np.sqrt(noise_pwr / 2.0) * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))
    iq = (iq + noise).astype(np.complex64)
    iq = iq - np.mean(iq)
    iq = iq / (np.sqrt(np.mean(np.abs(iq) ** 2)) + 1e-12)
    return iq


def test_modulation_capability_registry_dynamic_discovery() -> None:
    reg = ModulationCapabilityRegistry()
    all_mods = reg.list_all(include_unknown=False)
    assert len(all_mods) >= 15
    eligible = reg.list_eligible(min_level=5, require_synthetic=True)
    eligible_names = {m.canonical_name for m in eligible}
    assert len(eligible) >= 8
    assert {"BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "2-FSK", "4-FSK", "MSK"}.issubset(eligible_names)
    assert reg.normalize("noise") == "UNKNOWN"
    assert reg.get("UNKNOWN") is not None and not reg.get("UNKNOWN").l1_synthetic_gen


def test_crc16_frame_roundtrip_polarity_and_corruption_rejection() -> None:
    payload = b"HELLO_ASTRA"
    bits = build_crc16_frame_bits(payload)
    fv = scan_crc16_frames(bits)
    assert fv.crc_passed is True
    assert fv.payload_bytes == payload
    assert fv.inverted_polarity is False

    # 180-degree inverted polarity (BPSK ambiguity) must still recover exact payload
    fv_inv = scan_crc16_frames(bits ^ 1)
    assert fv_inv.crc_passed is True
    assert fv_inv.payload_bytes == payload
    assert fv_inv.inverted_polarity is True

    # Corrupt a payload bit -> MUST reject CRC (never fabricate pass!)
    bad = bits.copy()
    bad[45] ^= 1
    fv_bad = scan_crc16_frames(bad)
    assert fv_bad.sync_found is True
    assert fv_bad.crc_passed is False


def test_controlled_bpsk_framed_crc16_recovery() -> None:
    from astra_demodulation.src.inference import DemodulationEngine
    from astra_synchronization.src.inference import SynchronizationEngine

    payload = b"ASTRA_R2_OK"
    iq = _modulate_framed_capture("bpsk_rrc", payload, snr_db=20.0, cfo_hz=150.0, sps=8, seed=101)
    sync_res = SynchronizationEngine().synchronize(iq, {"modulation": "BPSK", "symbol_rate_hz": 24000.0, "sample_rate_hz": 192000.0})
    assert sync_res.success is True
    d_res = DemodulationEngine().demodulate({"modulation": "BPSK", "symbol_samples": sync_res.symbol_samples, "sample_rate_hz": 192000.0, "symbol_rate_hz": 24000.0})
    variants = [d_res] + list(getattr(d_res, "phase_variants", None) or [])
    matched = False
    for var in variants:
        hb = getattr(var, "hard_bits", None)
        if hb is None:
            continue
        fv = scan_crc16_frames(hb)
        if fv.crc_passed and fv.payload_bytes == payload:
            matched = True
            break
    assert matched, "Expected exact CRC-16 payload recovery on clean BPSK capture"


def test_unified_pipeline_rejects_noise_and_runs_blind() -> None:
    pipe = UnifiedRecoveryPipeline(device="cpu", top_k=3)
    rng = np.random.default_rng(9)
    noise = (rng.standard_normal(16384) + 1j * rng.standard_normal(16384)).astype(np.complex64)
    res_noise = pipe.analyze(noise, sample_rate_hz=192000.0, analysis_id="ana_noise")
    assert res_noise.status == "UNKNOWN"
    assert res_noise.frame_validation.crc_passed is False
