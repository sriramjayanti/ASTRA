"""R1 Unit & Integration Tests: KiwiSDR packet parsing, SigMF/OTA replay, burst detection, and <10s Rapid Triage."""

from __future__ import annotations

from pathlib import Path
import struct
import numpy as np

from phase2.sources import DeclaredOTASource, IQChunk, KiwiSDRConfig, KiwiSDRStreamSource, parse_kiwi_snd_packet
from phase2.streaming import BoundedBurstQueue, IQRingBuffer, StreamingBurstDetector
from phase2.triage import RapidTriageEngine

ROOT = Path(__file__).resolve().parent.parent.parent


def test_parse_kiwi_snd_packet_decodes_iq() -> None:
    # Build synthetic KiwiSDR SND packet: b'SND' + flags(1) + seq(4) + smeter(2) + 4 I/Q int16 pairs
    header = b"SND" + struct.pack("<BIH", 0, 1, 500)
    samples_be = struct.pack(">8h", 16384, -16384, 8192, 8192, 0, 32767, -32768, 0)
    iq = parse_kiwi_snd_packet(header + samples_be)
    assert iq is not None
    assert iq.dtype == np.complex64
    assert len(iq) == 4
    assert abs(iq[0].real - 0.5) < 1e-3
    assert abs(iq[0].imag + 0.5) < 1e-3
    assert parse_kiwi_snd_packet(b"BAD") is None


def test_ring_buffer_and_streaming_burst_detector_no_manual_crop() -> None:
    ring = IQRingBuffer(capacity_samples=16384)
    det = StreamingBurstDetector(threshold_db=5.0, min_burst_samples=2048, max_burst_samples=16384, hangover_chunks=0)
    q = BoundedBurstQueue(maxsize=8)

    rng = np.random.default_rng(123)
    # Chunk 0: pure low-level noise
    c0 = IQChunk(samples=(rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex64) * 0.05, sample_rate_hz=12000.0, center_freq_hz=14074000.0, source_id="kiwi")
    # Chunks 1-2: active burst
    t = np.arange(4096) / 12000.0
    sig = (np.exp(1j * 2 * np.pi * 800 * t) * 1.5).astype(np.complex64)
    c1 = IQChunk(samples=sig, sample_rate_hz=12000.0, center_freq_hz=14074000.0, source_id="kiwi", chunk_index=1)
    c2 = IQChunk(samples=sig, sample_rate_hz=12000.0, center_freq_hz=14074000.0, source_id="kiwi", chunk_index=2)
    # Chunk 3: noise again -> closes burst automatically
    c3 = IQChunk(samples=c0.samples, sample_rate_hz=12000.0, center_freq_hz=14074000.0, source_id="kiwi", chunk_index=3)

    for ch in (c0, c1, c2, c3):
        ring.write(ch.samples)
        for b in det.feed(ch):
            q.put_nowait(b)

    assert ring.total_written == 16384
    assert q.qsize() == 1
    burst = q.get(timeout=0.1)
    assert burst is not None
    assert len(burst.samples) == 8192
    assert burst.start_sample == 4096
    assert burst.estimated_snr_db > 10.0


def test_kiwisdr_graceful_fallback_and_rapid_triage_under_10s() -> None:
    fallback_wav = ROOT / "full_verification_suite" / "2fsk_snr20db_v3.wav"
    assert fallback_wav.is_file()

    # Unreachable host triggers automatic fallback to declared OTA capture without crashing
    src = KiwiSDRStreamSource(
        config=KiwiSDRConfig(host="127.0.0.1", port=65531, use_tls=False, timeout_s=0.3, freq_khz=14085.0, source_id="kiwi_test"),
        fallback_ota_path=fallback_wav,
        fallback_sample_rate_hz=192000.0,
        chunk_samples=8192,
    )
    chunks = list(src.stream_chunks(max_chunks=3))
    assert len(chunks) >= 1
    assert chunks[0].metadata.get("fallback_used") is True

    # Run Path A Rapid Triage on SigMF capture in test_signals/
    sigmf_src = DeclaredOTASource(
        file_path=ROOT / "test_signals" / "signal_01_qpsk_telemetry.sigmf-data",
        source_id="sigmf_test",
        chunk_samples=16384,
    )
    det = StreamingBurstDetector(threshold_db=3.0, min_burst_samples=2048)
    for ch in sigmf_src.stream_chunks(max_chunks=2):
        det.feed(ch)
    burst = det.flush()
    assert burst is not None

    triage = RapidTriageEngine(device="cpu", top_k=3)
    triage.warmup()
    res = triage.triage_burst(burst)
    assert res.status == "TRIAGE_READY"
    assert res.within_10s_sla is True
    assert res.triage_latency_ms <= 10_000.0
    assert res.estimated_modulation != ""
    assert res.estimated_symbol_rate_hz > 0.0
