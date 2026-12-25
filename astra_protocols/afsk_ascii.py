"""Generic 2-FSK / AFSK ASCII (8N1 UART) auto-baud decoder plugin for ASTRA."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .base import DecodeResult, ProtocolDecoder, SignalContext
from .rtty import _detect_two_tones, _tone_discriminator

AFSK_BAUDS = (110.0, 300.0, 600.0, 1200.0, 2400.0)


def _decode_uart_8n1(diff: np.ndarray, sps: float, invert: bool) -> Tuple[str, float, str]:
    """Synchronize on mark(1)->space(0) start bit and decode 8N1 ASCII bytes (LSB first)."""
    vals = -diff if invert else diff
    bits = vals >= 0.0
    n = bits.size
    if n < int(11 * sps):
        return "", 0.0, ""

    i = 1
    out: List[str] = []
    raw: List[str] = []
    total = 0
    good_stop = 0

    while i < n - int(10.0 * sps):
        if bits[i - 1] and not bits[i]:
            mid_start = int(round(i + 0.5 * sps))
            if mid_start >= n or bits[mid_start]:
                i += 1
                continue
            byte_val = 0
            fb = ["0"]
            ok = True
            for b in range(8):
                idx = int(round(i + (1.5 + b) * sps))
                if idx >= n:
                    ok = False
                    break
                bv = 1 if bits[idx] else 0
                byte_val |= bv << b
                fb.append(str(bv))
            stop_idx = int(round(i + 9.5 * sps))
            if not ok or stop_idx >= n:
                break
            total += 1
            if bits[stop_idx]:
                good_stop += 1
                fb.append("1")
                raw.append("".join(fb))
                if 32 <= byte_val <= 126 or byte_val in (9, 10, 13):
                    out.append(chr(byte_val))
                i = int(round(i + 9.8 * sps))
            else:
                i += 1
        else:
            i += 1

    text = "".join(out).strip()
    stop_ratio = (good_stop / total) if total > 0 else 0.0
    return text, stop_ratio, " ".join(raw)


class AFSKASCIIDecoder(ProtocolDecoder):
    """Auto-baud 2-FSK / AFSK asynchronous UART (8N1 ASCII) decoder."""

    name = "AFSK_ASCII"
    description = "2-FSK / AFSK asynchronous ASCII (8N1, 110/300/600/1200/2400 baud)"
    family = "2-FSK/AFSK"
    supports_crc = False

    def decode(self, ctx: SignalContext) -> DecodeResult:
        fs = ctx.sample_rate_hz
        x = ctx.as_real_audio()
        mark_hz, space_hz, snr_db = _detect_two_tones(x, fs)
        shift_hz = abs(mark_hz - space_hz)

        # Reject single-tone signals (CW/PSK31) by checking PSD ratio at the two peaks
        from scipy import signal as sp_signal

        nperseg = min(4096, max(512, x.size // 4))
        freqs, psd = sp_signal.welch(x, fs=fs, nperseg=nperseg)
        p_mark = float(psd[int(np.argmin(np.abs(freqs - mark_hz)))])
        p_space = float(psd[int(np.argmin(np.abs(freqs - space_hz)))])
        if min(p_mark, p_space) < 0.08 * max(p_mark, p_space, 1e-18):
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                verified_crc=False,
                status="NO_SIGNAL",
                detected_params={"mark_hz": round(mark_hz, 1), "space_hz": round(space_hz, 1), "shift_hz": round(shift_hz, 1)},
                warnings=["Only a single dominant tone detected; not a 2-FSK signal."],
            )

        best_score = -1.0
        best_res: Optional[Tuple[str, float, str, float, bool]] = None

        for baud in AFSK_BAUDS:
            sps = fs / baud
            if sps < 2.0 or x.size < int(12 * sps):
                continue
            diff = _tone_discriminator(x, fs, mark_hz, space_hz, baud)
            for inv in (False, True):
                text, stop_ratio, raw = _decode_uart_8n1(diff, sps, invert=inv)
                if not text:
                    continue
                printable = sum(1 for c in text if c.isalnum() or c in " .,?!-/:()'\"") / max(1, len(text))
                score = 0.45 * stop_ratio + 0.40 * printable + 0.15 * min(1.0, len(text) / 16.0)
                if score > best_score:
                    best_score = score
                    best_res = (text, stop_ratio, raw, baud, inv)

        if best_res is None:
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                verified_crc=False,
                status="NO_SIGNAL",
                detected_params={"mark_hz": round(mark_hz, 1), "space_hz": round(space_hz, 1), "shift_hz": round(shift_hz, 1)},
                warnings=["No valid 8N1 ASCII framing detected."],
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
