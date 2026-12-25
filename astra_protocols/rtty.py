"""RTTY (2-FSK, ITA2 / Baudot 5-bit) decoder plugin for ASTRA."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from .base import DecodeResult, ProtocolDecoder, SignalContext

# ITU-T ITA2 (US-TTY / Baudot) 5-bit tables
ITA2_LTRS: Dict[int, str] = {
    0: "", 1: "E", 2: "\n", 3: "A", 4: " ", 5: "S", 6: "I", 7: "U",
    8: "\r", 9: "D", 10: "R", 11: "J", 12: "N", 13: "F", 14: "C", 15: "K",
    16: "T", 17: "Z", 18: "L", 19: "W", 20: "H", 21: "Y", 22: "P", 23: "Q",
    24: "O", 25: "B", 26: "G", 27: "<FIGS>", 28: "M", 29: "X", 30: "V", 31: "<LTRS>",
}
ITA2_FIGS: Dict[int, str] = {
    0: "", 1: "3", 2: "\n", 3: "-", 4: " ", 5: "'", 6: "8", 7: "7",
    8: "\r", 9: "$", 10: "4", 11: "'", 12: ",", 13: "!", 14: ":", 15: "(",
    16: "5", 17: '"', 18: ")", 19: "2", 20: "#", 21: "6", 22: "0", 23: "1",
    24: "9", 25: "?", 26: "&", 27: "<FIGS>", 28: ".", 29: "/", 30: ";", 31: "<LTRS>",
}
_LTRS_ENC = {v: k for k, v in ITA2_LTRS.items() if len(v) == 1 and v not in ("\n", "\r", " ")}
_FIGS_ENC = {v: k for k, v in ITA2_FIGS.items() if len(v) == 1 and v not in ("\n", "\r", " ")}
_SHIFT_FIGS = 27
_SHIFT_LTRS = 31


def encode_rtty_audio(
    text: str,
    sample_rate_hz: float = 16000.0,
    mark_hz: float = 2295.0,
    space_hz: float = 2125.0,
    baud: float = 45.45,
    snr_db: Optional[float] = None,
    seed: int = 42,
) -> np.ndarray:
    """Generate clean or AWGN-impaired 2-FSK RTTY audio (1 start, 5 data LSB-first, 1.5 stop)."""
    bits: List[Tuple[int, float]] = [(1, 6.0)]  # idle mark preamble
    mode = "LTRS"
    for ch in text.upper():
        if ch == " ":
            code = 4
        elif ch == "\r":
            code = 8
        elif ch == "\n":
            code = 2
        elif ch in _LTRS_ENC:
            if mode != "LTRS":
                bits.append((0, 1.0))
                for i in range(5):
                    bits.append(((_SHIFT_LTRS >> i) & 1, 1.0))
                bits.append((1, 1.5))
                mode = "LTRS"
            code = _LTRS_ENC[ch]
        elif ch in _FIGS_ENC:
            if mode != "FIGS":
                bits.append((0, 1.0))
                for i in range(5):
                    bits.append(((_SHIFT_FIGS >> i) & 1, 1.0))
                bits.append((1, 1.5))
                mode = "FIGS"
            code = _FIGS_ENC[ch]
        else:
            continue
        bits.append((0, 1.0))  # start bit
        for i in range(5):
            bits.append(((code >> i) & 1, 1.0))
        bits.append((1, 1.5))  # stop bit
    bits.append((1, 6.0))  # idle mark tail

    phase = 0.0
    chunks: List[np.ndarray] = []
    for bit_val, bit_len in bits:
        n = max(1, int(round(bit_len * sample_rate_hz / baud)))
        freq = mark_hz if bit_val == 1 else space_hz
        dphi = 2.0 * np.pi * freq / sample_rate_hz
        ph = phase + dphi * np.arange(n, dtype=np.float64)
        chunks.append(np.sin(ph).astype(np.float32))
        phase = float((phase + dphi * n) % (2.0 * np.pi))

    sig = np.concatenate(chunks)
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        p_sig = float(np.mean(sig ** 2)) + 1e-12
        noise_std = np.sqrt(p_sig / (10.0 ** (snr_db / 10.0)))
        sig = (sig + rng.normal(0.0, noise_std, size=sig.shape)).astype(np.float32)
    return sig


def _detect_two_tones(x: np.ndarray, fs: float) -> Tuple[float, float, float]:
    """Find the two strongest separated tone peaks (defaulting to standard 2125/2295 Hz if weak)."""
    nperseg = min(4096, max(512, x.size // 4))
    freqs, psd = sp_signal.welch(x, fs=fs, nperseg=nperseg)
    mask = (freqs >= 150.0) & (freqs <= min(5000.0, 0.45 * fs))
    f_sub = freqs[mask]
    p_sub = psd[mask]
    if f_sub.size < 4:
        return 2295.0, 2125.0, 0.0

    idx1 = int(np.argmax(p_sub))
    f1 = float(f_sub[idx1])
    # Mask ±55 Hz around first peak to locate second distinct tone
    p2 = p_sub.copy()
    p2[np.abs(f_sub - f1) < 55.0] = 0.0
    idx2 = int(np.argmax(p2))
    f2 = float(f_sub[idx2])
    noise_med = float(np.median(p_sub)) + 1e-18
    snr_db = float(10.0 * np.log10((0.5 * (p_sub[idx1] + p_sub[idx2]) + 1e-18) / noise_med))
    hi, lo = max(f1, f2), min(f1, f2)
    return hi, lo, snr_db


def _tone_discriminator(x: np.ndarray, fs: float, mark_hz: float, space_hz: float, baud: float) -> np.ndarray:
    """Quadrature matched filter energy difference: positive = mark (1), negative = space (0)."""
    t = np.arange(x.size, dtype=np.float64) / fs
    win_n = max(3, int(round(fs / max(baud, 1.0) * 0.85)))
    kernel = np.ones(win_n, dtype=np.float64) / float(win_n)

    def _band_env(freq_hz: float) -> np.ndarray:
        bb = x.astype(np.float64) * np.exp(-1j * 2.0 * np.pi * freq_hz * t)
        re = np.convolve(bb.real, kernel, mode="same")
        im = np.convolve(bb.imag, kernel, mode="same")
        return np.sqrt(re * re + im * im)

    return (_band_env(mark_hz) - _band_env(space_hz)).astype(np.float32)


def _decode_ita2_stream(diff: np.ndarray, sps: float, invert: bool) -> Tuple[str, float, str]:
    """Synchronize on mark->space start bit transitions and decode 5-bit ITA2 frames."""
    vals = -diff if invert else diff
    bits = vals >= 0.0
    n = bits.size
    step = sps
    if n < int(8 * step):
        return "", 0.0, ""

    i = 1
    out: List[str] = []
    raw: List[str] = []
    mode = "LTRS"
    total_frames = 0
    good_stop = 0

    while i < n - int(7.5 * step):
        # Detect mark (1) -> space (0) start-bit edge
        if bits[i - 1] and not bits[i]:
            mid_start = int(round(i + 0.5 * step))
            if mid_start >= n or bits[mid_start]:
                i += 1
                continue
            code = 0
            frame_bits = ["0"]
            valid = True
            for b in range(5):
                idx = int(round(i + (1.5 + b) * step))
                if idx >= n:
                    valid = False
                    break
                bv = 1 if bits[idx] else 0
                code |= bv << b
                frame_bits.append(str(bv))
            stop_idx = int(round(i + 6.75 * step))
            if not valid or stop_idx >= n:
                break
            total_frames += 1
            if bits[stop_idx]:
                good_stop += 1
                frame_bits.append("1")
                raw.append("".join(frame_bits))
                if code == _SHIFT_FIGS:
                    mode = "FIGS"
                elif code == _SHIFT_LTRS:
                    mode = "LTRS"
                else:
                    ch = (ITA2_FIGS if mode == "FIGS" else ITA2_LTRS).get(code, "")
                    if ch:
                        out.append(ch)
                i = int(round(i + 7.2 * step))
            else:
                i += 1
        else:
            i += 1

    text = "".join(out).strip()
    stop_ratio = (good_stop / total_frames) if total_frames > 0 else 0.0
    return text, stop_ratio, " ".join(raw)


class RTTYDecoder(ProtocolDecoder):
    """RTTY 2-FSK decoder with auto tone-pair detection, baud probing, and ITA2/Baudot."""

    name = "RTTY"
    description = "Radio Teletype (2-FSK, ITA2/Baudot 5-bit, 45.45/50/75/100 baud)"
    family = "2-FSK"
    supports_crc = False

    def decode(self, ctx: SignalContext) -> DecodeResult:
        fs = ctx.sample_rate_hz
        x = ctx.as_real_audio()
        mark_hz, space_hz, snr_db = _detect_two_tones(x, fs)
        shift_hz = abs(mark_hz - space_hz)

        candidate_bauds = [45.45, 50.0, 75.0, 100.0]
        best_score = -1.0
        best_res: Optional[Tuple[str, float, str, float, bool]] = None

        for baud in candidate_bauds:
            sps = fs / baud
            if x.size < int(10 * sps):
                continue
            diff = _tone_discriminator(x, fs, mark_hz, space_hz, baud)
            for inv in (False, True):
                text, stop_ratio, raw = _decode_ita2_stream(diff, sps, invert=inv)
                if not text:
                    continue
                printable = sum(1 for c in text if c.isalnum() or c in " .,?!-/:()\r\n") / max(1, len(text))
                score = 0.50 * stop_ratio + 0.35 * printable + 0.15 * min(1.0, len(text) / 16.0)
                if score > best_score:
                    best_score = score
                    best_res = (text, stop_ratio, raw, baud, inv)

        if best_res is None:
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                status="NO_SIGNAL",
                detected_params={"mark_hz": round(mark_hz, 1), "space_hz": round(space_hz, 1), "shift_hz": round(shift_hz, 1)},
                warnings=["No valid ITA2 start/stop framing detected."],
            )

        text, stop_ratio, raw, baud, inv = best_res
        snr_score = float(np.clip((snr_db - 4.0) / 18.0, 0.0, 1.0))
        conf = float(np.clip(0.65 * best_score + 0.35 * snr_score, 0.0, 0.99))

        return DecodeResult(
            protocol=self.name,
            decoded_text=text,
            confidence=conf,
            verified_crc=False,
            status="ESTIMATED_UNVERIFIED",
            detected_params={
                "mark_hz": round(mark_hz, 1),
                "space_hz": round(space_hz, 1),
                "shift_hz": round(shift_hz, 1),
                "baud": baud,
                "inverted": inv,
                "stop_bit_ratio": round(stop_ratio, 3),
                "peak_snr_db": round(snr_db, 1),
            },
            raw_bits=raw,
        )
