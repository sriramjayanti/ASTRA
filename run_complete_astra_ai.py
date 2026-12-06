"""
ASTRA Complete End-to-End AI Pipeline Runner.
Executes Stages 1-14 + Explainability on a realistic synthetic QPSK capture.
"""

from __future__ import annotations

import numpy as np


def _generate_demo_qpsk_iq(sample_rate: float = 192000.0, symbol_rate: float = 9600.0, snr_db: float = 18.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    sps = int(round(sample_rate / symbol_rate))
    n_symbols = 512
    bits = rng.integers(0, 2, size=n_symbols * 2, dtype=np.uint8)
    i_sym = 2 * bits[0::2].astype(np.float32) - 1.0
    q_sym = 2 * bits[1::2].astype(np.float32) - 1.0
    qpsk_syms = (i_sym + 1j * q_sym) / np.sqrt(2.0)

    up = np.zeros(n_symbols * sps, dtype=np.complex64)
    up[::sps] = qpsk_syms
    t_rrc = np.arange(-4 * sps, 4 * sps + 1) / sps
    h = np.sinc(t_rrc) * np.cos(0.35 * np.pi * t_rrc)
    h /= np.sqrt(np.sum(h ** 2))
    shaped = np.convolve(up, h, mode="same")

    t = np.arange(len(shaped)) / sample_rate
    cfo_iq = shaped * np.exp(1j * 2.0 * np.pi * 1186.4 * t)
    sig_power = float(np.mean(np.abs(cfo_iq) ** 2)) + 1e-12
    noise_std = np.sqrt(sig_power / (10.0 ** (snr_db / 10.0)) / 2.0)
    noise = (rng.normal(0.0, noise_std, len(cfo_iq)) + 1j * rng.normal(0.0, noise_std, len(cfo_iq))).astype(np.complex64)
    return (cfo_iq + noise).astype(np.complex64)


def main() -> int:
    from astra_cli.analyze import run_full_pipeline
    from astra_bitstream_transformer.src.inference import BitstreamStructureModel

    print("=" * 80)
    print("  ASTRA END-TO-END AUTONOMOUS SIGNAL ANALYSIS PIPELINE")
    print("=" * 80)

    sample_rate = 192000.0
    raw_iq = _generate_demo_qpsk_iq(sample_rate=sample_rate, symbol_rate=9600.0, snr_db=18.0)
    print(f"\n[INGESTION] Generated {len(raw_iq)} complex64 IQ samples @ {sample_rate:.0f} Hz")

    results = run_full_pipeline(
        iq_data=raw_iq,
        sample_rate=sample_rate,
        source_name="DEMO_QPSK_9600",
        top_k=1,
        device="cpu",
    )
    stages = results.get("stages", {})
    summary = results.get("summary", {})

    mod = stages.get("modulation", {})
    sr = stages.get("symbol_rate", {})
    const = stages.get("constellation", {})
    sync = stages.get("synchronization", {})
    demod = stages.get("demodulation", {})
    intl = stages.get("interleaver", {})
    fec = stages.get("fec", {})
    val = stages.get("validation", {})
    bs = stages.get("bitstream", {})
    pay = stages.get("payload", {})

    print(f"  [STAGE 3] Modulation Fusion : {mod.get('predicted_class')} ({mod.get('confidence', 0):.2%})")
    print(f"  [STAGE 4] Symbol Rate       : {sr.get('estimated_baud')} Baud (SPS={sr.get('sps')})")
    print(f"  [RF]      Broad Family      : {const.get('family')} ({const.get('confidence', 0):.2%})")
    print(f"  [STAGE 6] Synchronization   : {sync.get('status')} (CFO={sync.get('cfo_hz')} Hz, EVM={sync.get('evm_percent')}%)")
    print(f"  [STAGE 7] Demodulation      : {demod.get('bit_count')} bits")
    print(f"  [STAGE 8] Interleaver       : {intl.get('type')}")
    print(f"  [STAGE 9] FEC               : {fec.get('code')}")
    print(f"  [STAGE 10] Validation       : passed={val.get('passed')} (conf={val.get('confidence', 0):.2%})")
    print(f"  [STAGE 12] Bitstream        : entropy={bs.get('entropy')}, frame_len={bs.get('frame_length_bits')}")

    try:
        bs_model = BitstreamStructureModel()
        print(f"  [STAGE 13] Transformer      : {type(bs_model).__name__} ready")
    except Exception as e:
        print(f"  [STAGE 13] Transformer      : {e}")

    print(f"  [STAGE 14] Payload Bytes    : {pay.get('byte_count', 0)} bytes")
    print("\n" + "=" * 80)
    print(f"  STATUS: {summary.get('overall_status')} ({summary.get('overall_confidence', 0):.2%}) | Elapsed: {summary.get('elapsed_ms')} ms")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
