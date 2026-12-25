"""PSK31 (BPSK31, 31.25 baud DBPSK + ARRL Varicode) decoder plugin for ASTRA."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from .base import DecodeResult, ProtocolDecoder, SignalContext

# Core ARRL PSK31 Varicode table (printable ASCII + whitespace; no '00' inside any code)
VARICODE_ENCODE: Dict[str, str] = {
    " ": "1", "e": "11", "t": "101", "o": "111", "a": "1011", "n": "1101",
    "i": "1111", "s": "10101", "r": "10111", "h": "101011", "l": "11011",
    "d": "101101", "c": "101111", "u": "110111", "m": "111011", "f": "111101",
    "p": "111111", "g": "1011011", "w": "1101011", "y": "1011101", "b": "1011111",
    "v": "1101101", "k": "10111111", "x": "11101111", "j": "11110111", "q": "11111011",
    "z": "11111101",
    "E": "1110111", "T": "11011011", "O": "1110101", "A": "1111101", "N": "11011101",
    "I": "1111111", "S": "11101101", "R": "11110101", "H": "1010111", "L": "111011011",
    "D": "11010101", "C": "1010101", "U": "11011111", "M": "10111011", "F": "11101011",
    "P": "10101101", "G": "10101111", "W": "10110101", "Y": "10110111", "B": "10111101",
    "V": "11010111", "K": "101111011", "X": "101110111", "J": "111101101", "Q": "111011101",
    "Z": "110111011",
    "0": "101101111", "1": "1011110111", "2": "1110110111", "3": "11111111",
    "4": "1011101111", "5": "101011111", "6": "101101011", "7": "101101101",
    "8": "1011011101", "9": "101110101",
    ".": "101011101", ",": "111010111", "?": "101010111", "!": "111111111",
    "-": "110101", "/": "110101111", ":": "111101011", "=": "101010101",
    "\r": "11111", "\n": "11101",
}
VARICODE_DECODE: Dict[str, str] = {v: k for k, v in VARICODE_ENCODE.items()}
BAUD_PSK31 = 31.25


def encode_psk31_audio(
    text: str,
    sample_rate_hz: float = 8000.0,
    carrier_hz: float = 1000.0,
    snr_db: Optional[float] = None,
    seed: int = 42,
) -> np.ndarray:
    """Generate clean or AWGN-impaired BPSK31 (DBPSK + Varicode) audio for testing."""
    bit_parts = ["00000000"]  # preamble reversals (classic PSK31 idle)
    for ch in text:
        code = VARICODE_ENCODE.get(ch)
        if code is None:
            code = VARICODE_ENCODE.get(ch.lower())
        if code is not None:
            bit_parts.append(code + "00")
    bit_parts.append("11111111")  # steady carrier tail
    bit_str = "".join(bit_parts)

    sps = max(8, int(round(sample_rate_hz / BAUD_PSK31)))
    # DBPSK: bit '0' flips phase by pi; bit '1' keeps phase
    syms: List[float] = []
    cur = 1.0
    for b in bit_str:
        if b == "0":
            cur = -cur
        syms.append(cur)

    # Raised-cosine-like half-sine pulse shaping for phase reversals
    env = np.empty(len(syms) * sps, dtype=np.float32)
    t_sym = np.linspace(0.0, np.pi, sps, dtype=np.float32)
    for i, s in enumerate(syms):
        prev = syms[i - 1] if i > 0 else s
        if s == prev:
            env[i * sps : (i + 1) * sps] = s
        else:
            env[i * sps : (i + 1) * sps] = prev * np.cos(t_sym)

    t = np.arange(env.size, dtype=np.float64) / sample_rate_hz
    sig = (env * np.cos(2.0 * np.pi * carrier_hz * t)).astype(np.float32)
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        p_sig = float(np.mean(sig ** 2)) + 1e-12
        noise_std = np.sqrt(p_sig / (10.0 ** (snr_db / 10.0)))
        sig = (sig + rng.normal(0.0, noise_std, size=sig.shape)).astype(np.float32)
    return sig


def _decode_varicode(bits: np.ndarray) -> Tuple[str, float]:
    bit_str = "".join("1" if b else "0" for b in bits.tolist())
    tokens = [tok for tok in bit_str.split("00") if tok]
    if not tokens:
        return "", 0.0
    chars: List[str] = []
    valid = 0
    for tok in tokens:
        if set(tok) == {"1"} and len(tok) >= 6:
            continue  # trailing carrier idle
        ch = VARICODE_DECODE.get(tok)
        if ch is not None:
            chars.append(ch)
            valid += 1
    return "".join(chars).strip(), (valid / len(tokens))


class PSK31Decoder(ProtocolDecoder):
    """BPSK31 decoder (31.25 baud DBPSK + ARRL Varicode)."""

    name = "PSK31"
    description = "Phase Shift Keying 31.25 baud (DBPSK + ARRL Varicode)"
    family = "BPSK"
    supports_crc = False

    def decode(self, ctx: SignalContext) -> DecodeResult:
        fs = ctx.sample_rate_hz
        x = ctx.as_real_audio()
        nperseg = min(4096, max(512, x.size // 4))
        freqs, psd = sp_signal.welch(x, fs=fs, nperseg=nperseg)
        hi = min(4000.0, 0.45 * fs)
        mask = (freqs >= 150.0) & (freqs <= hi)
        if not np.any(mask):
            return DecodeResult(protocol=self.name, decoded_text="", confidence=0.0, status="NO_SIGNAL")
        f_sub, p_sub = freqs[mask], psd[mask]
        idx = int(np.argmax(p_sub))
        carrier_hz = float(f_sub[idx])
        noise_med = float(np.median(p_sub)) + 1e-18
        snr_db = float(10.0 * np.log10((float(p_sub[idx]) + 1e-18) / noise_med))

        # Mix carrier to baseband and filter to ~55 Hz BW
        t = np.arange(x.size, dtype=np.float64) / fs
        bb = x.astype(np.float64) * np.exp(-1j * 2.0 * np.pi * carrier_hz * t)
        bw = min(55.0, 0.2 * fs)
        sos = sp_signal.butter(4, bw / (0.5 * fs), btype="low", output="sos")
        bb = sp_signal.sosfiltfilt(sos, bb)

        # Fine residual CFO removal via BPSK squaring loop (cancels 0/pi flips)
        # Estimate 2*df from peak of zero-padded FFT of bb**2
        n_fft = 1 << int(np.ceil(np.log2(max(4096, bb.size * 4))))
        sq_spec = np.abs(np.fft.fftshift(np.fft.fft(bb * bb, n=n_fft)))
        sq_freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs))
        # Restrict fine search to ±25 Hz around coarse Welch peak
        fine_mask = np.abs(sq_freqs) <= 50.0
        if np.any(fine_mask):
            sf_sub = sq_freqs[fine_mask]
            sp_sub = sq_spec[fine_mask]
            df_hz = 0.5 * float(sf_sub[int(np.argmax(sp_sub))])
            carrier_hz = carrier_hz + df_hz
            bb = bb * np.exp(-1j * 2.0 * np.pi * df_hz * t)

        sps = fs / BAUD_PSK31
        if bb.size < int(10 * sps):
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                status="NO_SIGNAL",
                warnings=["Capture too short for 31.25 baud PSK31 symbol recovery."],
            )

        # Evaluate 16 fractional symbol-timing phases and pick best valid Varicode score
        best_score = -1.0
        best_text = ""
        best_valid = 0.0
        best_bits = ""
        best_off = 0

        for step_idx in range(16):
            offset = (step_idx / 16.0) * sps
            idxs = np.arange(offset, bb.size - 1, sps).astype(np.int64)
            if idxs.size < 8:
                continue
            syms = bb[idxs]
            # Differential dot product: >0 same phase (bit 1), <=0 phase reversal (bit 0)
            diff = np.real(syms[1:] * np.conj(syms[:-1]))
            bits = diff > 0.0
            text, valid_ratio = _decode_varicode(bits)
            score = 0.65 * valid_ratio + 0.35 * min(1.0, len(text) / 16.0)
            if text and score > best_score:
                best_score = score
                best_text = text
                best_valid = valid_ratio
                best_bits = "".join("1" if b else "0" for b in bits.tolist())
                best_off = int(round(offset))

        if not best_text:
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                status="NO_SIGNAL",
                detected_params={"carrier_hz": round(carrier_hz, 1), "baud": BAUD_PSK31, "peak_snr_db": round(snr_db, 1)},
                warnings=["No valid PSK31 Varicode stream recovered."],
            )

        snr_score = float(np.clip((snr_db - 4.0) / 18.0, 0.0, 1.0))
        conf = float(np.clip(0.65 * best_valid + 0.35 * snr_score, 0.0, 0.99))
        return DecodeResult(
            protocol=self.name,
            decoded_text=best_text,
            confidence=conf,
            verified_crc=False,
            status="ESTIMATED_UNVERIFIED",
            detected_params={
                "carrier_hz": round(carrier_hz, 1),
                "baud": BAUD_PSK31,
                "timing_offset_samples": best_off,
                "valid_varicode_ratio": round(best_valid, 3),
                "peak_snr_db": round(snr_db, 1),
            },
            raw_bits=best_bits,
        )
