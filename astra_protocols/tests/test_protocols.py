"""Unit tests for ASTRA Protocol Decoder Plugin Framework (CW/Morse, RTTY, PSK31)."""

from __future__ import annotations

import numpy as np

from astra_protocols import (
    CWMorseDecoder,
    PSK31Decoder,
    RTTYDecoder,
    SignalContext,
    build_default_registry,
)
from astra_protocols.ax25 import crc16_x25, decode_ax25_from_nrzi_bits, encode_ax25_nrzi_bits
from astra_protocols.cw_morse import encode_morse_audio
from astra_protocols.pocsag import _decode_pocsag_bits, encode_pocsag_bits, pocsag_bch_check, pocsag_bch_encode
from astra_protocols.psk31 import encode_psk31_audio
from astra_protocols.rtty import encode_rtty_audio


def test_registry_lists_default_plugins():
    reg = build_default_registry()
    assert reg.list_protocols() == ["AFSK_ASCII", "AX25", "CW_MORSE", "POCSAG", "PSK31", "RTTY"]


def test_cw_morse_roundtrip_clean_and_noisy():
    dec = CWMorseDecoder()
    for snr in (None, 15.0):
        wav = encode_morse_audio("CQ ASTRA TEST", sample_rate_hz=16000.0, tone_hz=700.0, wpm=20.0, snr_db=snr)
        res = dec.decode(SignalContext.from_array(wav, 16000.0))
        assert res.protocol == "CW_MORSE"
        assert res.verified_crc is False
        assert res.status == "ESTIMATED_UNVERIFIED"
        assert "CQ" in res.decoded_text and "ASTRA" in res.decoded_text and "TEST" in res.decoded_text
        assert res.confidence >= 0.7


def test_rtty_roundtrip_clean_and_noisy():
    dec = RTTYDecoder()
    for snr in (None, 15.0):
        wav = encode_rtty_audio("CQ ASTRA 42", sample_rate_hz=16000.0, baud=45.45, snr_db=snr)
        res = dec.decode(SignalContext.from_array(wav, 16000.0))
        assert res.protocol == "RTTY"
        assert res.verified_crc is False
        assert "ASTRA" in res.decoded_text and "42" in res.decoded_text
        assert res.detected_params["baud"] == 45.45
        assert res.confidence >= 0.65


def test_psk31_roundtrip_clean():
    dec = PSK31Decoder()
    wav = encode_psk31_audio("hello astra", sample_rate_hz=8000.0, carrier_hz=1000.0, snr_db=None)
    res = dec.decode(SignalContext.from_array(wav, 8000.0))
    assert res.protocol == "PSK31"
    assert res.verified_crc is False
    assert "hello" in res.decoded_text.lower() or "astra" in res.decoded_text.lower()
    assert res.confidence >= 0.5


def test_auto_decode_picks_correct_plugin():
    reg = build_default_registry()
    cw = encode_morse_audio("SOS ASTRA", sample_rate_hz=16000.0, tone_hz=750.0, wpm=18.0)
    best = reg.auto_decode(SignalContext.from_array(cw, 16000.0))
    assert best is not None
    assert best.protocol == "CW_MORSE"
    assert "SOS" in best.decoded_text


def test_pure_noise_never_claims_crc_verified():
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.2, size=32000).astype(np.float32)
    reg = build_default_registry()
    for res in reg.decode_all(SignalContext.from_array(noise, 16000.0)):
        assert res.verified_crc is False


def test_pocsag_bch_and_frame_roundtrip():
    cw = pocsag_bch_encode(0x12345)
    assert pocsag_bch_check(cw) is True
    assert pocsag_bch_check(cw ^ 1) is False  # single-bit flip rejected by parity
    bits = encode_pocsag_bits(address=123456, message="ASTRA OK")
    text, ok_cw, tot_cw, addr = _decode_pocsag_bits(bits)
    assert ok_cw == tot_cw and ok_cw >= 3
    assert addr == 123456
    assert "ASTRA OK" in text


def test_ax25_nrzi_unstuffing_and_crc16_x25_roundtrip():
    assert crc16_x25(b"123456789") == 0x906E  # standard CRC-16-X.25 check value
    nrzi = encode_ax25_nrzi_bits("APRS", "ASTRA1", "HELLO FROM ASTRA")
    frames = decode_ax25_from_nrzi_bits(nrzi)
    assert len(frames) == 1
    src, dst, info, _fcs = frames[0]
    assert src == "ASTRA1"
    assert dst == "APRS"
    assert info == "HELLO FROM ASTRA"


def test_wideband_channelizer_splits_two_signals():
    from astra_protocols import channelize_wideband

    fs = 128000.0
    n = 65536
    t = np.arange(n, dtype=np.float64) / fs
    rng = np.random.default_rng(7)
    noise = 0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    # Two separated narrowband signals at -30 kHz and +20 kHz
    s1 = 0.8 * np.exp(1j * 2.0 * np.pi * (-30000.0) * t)
    s2 = 0.6 * np.exp(1j * 2.0 * np.pi * (+20000.0) * t)
    iq = (s1 + s2 + noise).astype(np.complex64)

    chans = channelize_wideband(iq, fs, min_snr_db=12.0, min_separation_hz=5000.0, max_channels=4)
    assert len(chans) == 2
    offsets = sorted(round(c.offset_hz / 1000.0) for c in chans)
    assert abs(offsets[0] - (-30)) <= 2
    assert abs(offsets[1] - 20) <= 2
    assert all(c.context.sample_rate_hz <= 25600.0 for c in chans)


def test_uint8_wav_loader_and_real_pocsag_ota_decode():
    from pathlib import Path
    from astra_cli.analyze import load_iq_file
    from astra_protocols import POCSAGDecoder, channelize_wideband, load_wav_iq

    p = Path("recordings/ota/r1_b_pocsag_2fsk_128khz.wav")
    if not p.exists():
        return
    iq1, fs1 = load_wav_iq(p)
    iq2, fs2 = load_iq_file(p)
    assert fs1 == 128000.0 and fs2 == 128000.0
    assert np.iscomplexobj(iq1) and np.iscomplexobj(iq2)
    assert iq1.size == iq2.size

    chans = channelize_wideband(iq1, fs1, min_snr_db=10.0, max_channels=4, target_sample_rate_hz=24000.0)
    assert len(chans) >= 1
    dec = POCSAGDecoder()
    verified_pages = [dec.decode(c.context) for c in chans]
    assert any(r.verified_crc and "WEST2" in r.decoded_text for r in verified_pages)


def test_blind_interleaver_and_fec_identification():
    from astra_fec.src.convolutional import encode_convolutional
    from astra_interleaver.src.block import interleave_block
    from astra_protocols.blind_chain import analyze_blind_chain, identify_fec, identify_interleaver

    # 1. Structured ASCII interleaved with 8x8 block interleaver
    msg = (b"ASTRA_BLIND_TEXT" * 8)  # 128 bytes, very low byte entropy
    raw_bits = np.unpackbits(np.frombuffer(msg, dtype=np.uint8))
    int_bits, _ = interleave_block(raw_bits, None, rows=8, cols=8)
    hyps = identify_interleaver(int_bits, block_grids=((8, 8), (4, 8), (8, 16)), top_k=3)
    assert len(hyps) >= 1
    assert hyps[0].family in ("block", "identity", "helical")

    # 2. Real Conv(K=7, r=1/2) codeword detected and verified via re-encoding agreement
    rng = np.random.default_rng(99)
    info = rng.integers(0, 2, size=80, dtype=np.uint8)
    coded = encode_convolutional(info, constraint_length=7, generators_octal=[171, 133], termination="terminated")
    fec_hyps = identify_fec(coded, top_k=4)
    assert fec_hyps[0].family == "convolutional"
    assert fec_hyps[0].verified is True
    assert fec_hyps[0].reencode_match >= 0.99

    # 3. Combined blind chain report returns honest JSON-serializable summary
    rep = analyze_blind_chain(coded)
    assert rep["best_fec"]["family"] == "convolutional"
    assert rep["bit_count"] == int(coded.size)
