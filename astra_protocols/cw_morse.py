"""CW (Morse code) adaptive decoder plugin for ASTRA."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from .base import DecodeResult, ProtocolDecoder, SignalContext

# ITU-R M.1677-1 Morse code table (ASCII -> dit/dah string)
MORSE_ENCODE_MAP: Dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "'": ".----.",
    "!": "-.-.--", "/": "-..-.", "(": "-.--.", ")": "-.--.-",
    "&": ".-...", ":": "---...", ";": "-.-.-.", "=": "-...-",
    "+": ".-.-.", "-": "-....-", "_": "..--.-", '"': ".-..-.",
    "$": "...-..-", "@": ".--.-.",
}
MORSE_DECODE_MAP: Dict[str, str] = {v: k for k, v in MORSE_ENCODE_MAP.items()}


def _otsu_threshold(values: np.ndarray) -> float:
    """Compute Otsu threshold separating key-OFF noise from key-ON tone energy."""
    vmax = float(np.max(values))
    vmin = float(np.min(values))
    if vmax - vmin < 1e-8:
        return vmin + 0.5 * (vmax - vmin)
    hist, edges = np.histogram(values, bins=64, range=(vmin, vmax))
    centers = 0.5 * (edges[:-1] + edges[1:])
    total = float(np.sum(hist))
    w_bg = 0.0
    sum_total = float(np.sum(hist * centers))
    sum_bg = 0.0
    best_var = -1.0
    best_thr = 0.5 * (vmin + vmax)
    for count, center in zip(hist, centers):
        w_bg += float(count)
        if w_bg <= 0.0:
            continue
        w_fg = total - w_bg
        if w_fg <= 0.0:
            break
        sum_bg += float(count) * float(center)
        mu_bg = sum_bg / w_bg
        mu_fg = (sum_total - sum_bg) / w_fg
        var_between = w_bg * w_fg * (mu_bg - mu_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thr = float(center)
    return best_thr


def _extract_runs(keyed: np.ndarray, hop_ms: float) -> List[Tuple[bool, float]]:
    """Convert boolean keyed array to list of (is_on, duration_ms)."""
    if keyed.size == 0:
        return []
    changes = np.flatnonzero(np.diff(keyed.astype(np.int8)) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [keyed.size]))
    runs: List[Tuple[bool, float]] = []
    for s, e in zip(starts, ends):
        dur_ms = (e - s) * hop_ms
        if dur_ms >= hop_ms:  # drop sub-frame glitches
            runs.append((bool(keyed[s]), float(dur_ms)))
    return runs


def _estimate_dit_ms(on_durs: np.ndarray) -> float:
    """Estimate unit dit duration (ms) via 2-cluster 1D split on ON runs."""
    if on_durs.size == 0:
        return 60.0
    if on_durs.size < 4:
        return float(np.min(on_durs))
    # Simple 2-means initialized at 20th and 80th percentiles
    c1 = float(np.percentile(on_durs, 20))
    c2 = float(np.percentile(on_durs, 80))
    for _ in range(12):
        mid = 0.5 * (c1 + c2)
        g1 = on_durs[on_durs <= mid]
        g2 = on_durs[on_durs > mid]
        if g1.size == 0 or g2.size == 0:
            break
        nc1 = float(np.median(g1))
        nc2 = float(np.median(g2))
        if abs(nc1 - c1) < 0.2 and abs(nc2 - c2) < 0.2:
            break
        c1, c2 = nc1, nc2
    # If two clear clusters (dah ~ 3 * dit), trust c1 as dit
    if c2 >= 1.9 * c1:
        return c1
    # Otherwise assume mostly dits or mostly dahs — take lower quartile as dit proxy
    return float(np.percentile(on_durs, 25))


def encode_morse_audio(
    text: str,
    sample_rate_hz: float = 16000.0,
    tone_hz: float = 700.0,
    wpm: float = 20.0,
    snr_db: Optional[float] = None,
    seed: int = 42,
) -> np.ndarray:
    """Generate clean or AWGN-impaired CW Morse audio for testing."""
    dit_s = 1.2 / max(wpm, 1.0)
    dit_n = max(1, int(round(dit_s * sample_rate_hz)))
    ramp_n = max(1, min(dit_n // 10, int(0.004 * sample_rate_hz)))

    chunks: List[np.ndarray] = [np.zeros(dit_n * 3, dtype=np.float32)]
    words = text.upper().strip().split()
    for wi, word in enumerate(words):
        for ci, ch in enumerate(word):
            code = MORSE_ENCODE_MAP.get(ch)
            if not code:
                continue
            for si, sym in enumerate(code):
                dur_n = dit_n if sym == "." else 3 * dit_n
                t = np.arange(dur_n, dtype=np.float32) / float(sample_rate_hz)
                env = np.ones(dur_n, dtype=np.float32)
                if 2 * ramp_n < dur_n:
                    r = np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)
                    env[:ramp_n] = r
                    env[-ramp_n:] = r[::-1]
                chunks.append(env * np.sin(2.0 * np.pi * tone_hz * t).astype(np.float32))
                if si < len(code) - 1:
                    chunks.append(np.zeros(dit_n, dtype=np.float32))
            if ci < len(word) - 1:
                chunks.append(np.zeros(3 * dit_n, dtype=np.float32))
        if wi < len(words) - 1:
            chunks.append(np.zeros(7 * dit_n, dtype=np.float32))
    chunks.append(np.zeros(dit_n * 3, dtype=np.float32))

    sig = np.concatenate(chunks)
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        p_sig = float(np.mean(sig ** 2)) + 1e-12
        noise_std = np.sqrt(p_sig / (10.0 ** (snr_db / 10.0)))
        sig = (sig + rng.normal(0.0, noise_std, size=sig.shape)).astype(np.float32)
    return sig


class CWMorseDecoder(ProtocolDecoder):
    """Adaptive CW (Morse) decoder using PSD tone locking and Otsu keying."""

    name = "CW_MORSE"
    description = "Continuous-wave (Morse code) adaptive tone & ITU-R decoder"
    family = "OOK/CW"
    supports_crc = False

    def decode(self, ctx: SignalContext) -> DecodeResult:
        fs = ctx.sample_rate_hz
        z = ctx.as_complex_baseband() if ctx.is_complex else None

        if z is None:
            x = ctx.as_real_audio()
            nperseg = min(4096, max(256, x.size // 4))
            freqs, psd = sp_signal.welch(x, fs=fs, nperseg=nperseg)
            # Search audible CW band (200 Hz .. min(4000 Hz, 0.45*fs))
            hi = min(4000.0, 0.45 * fs)
            mask = (freqs >= 150.0) & (freqs <= hi)
            if not np.any(mask):
                mask = freqs > 0.0
            f_sub = freqs[mask]
            p_sub = psd[mask]
            peak_idx = int(np.argmax(p_sub))
            tone_hz = float(f_sub[peak_idx])
            noise_med = float(np.median(p_sub)) + 1e-18
            peak_snr_db = float(10.0 * np.log10((float(p_sub[peak_idx]) + 1e-18) / noise_med))

            # Mix tone to DC and low-pass filter to isolate keying envelope
            t = np.arange(x.size, dtype=np.float64) / fs
            bb = x.astype(np.float64) * np.exp(-1j * 2.0 * np.pi * tone_hz * t)
            bw = min(150.0, 0.25 * fs)
            sos = sp_signal.butter(4, bw / (0.5 * fs), btype="low", output="sos")
            env_full = np.abs(sp_signal.sosfiltfilt(sos, bb)).astype(np.float32)
        else:
            # Complex baseband: lock to peak PSD tone
            nperseg = min(4096, max(256, z.size // 4))
            freqs, psd = sp_signal.welch(z, fs=fs, nperseg=nperseg, return_onesided=False)
            peak_idx = int(np.argmax(psd))
            tone_hz = float(freqs[peak_idx])
            noise_med = float(np.median(psd)) + 1e-18
            peak_snr_db = float(10.0 * np.log10((float(psd[peak_idx]) + 1e-18) / noise_med))
            t = np.arange(z.size, dtype=np.float64) / fs
            bb = z.astype(np.complex128) * np.exp(-1j * 2.0 * np.pi * tone_hz * t)
            bw = min(150.0, 0.25 * fs)
            sos = sp_signal.butter(4, bw / (0.5 * fs), btype="low", output="sos")
            env_full = np.abs(sp_signal.sosfiltfilt(sos, bb)).astype(np.float32)

        # Downsample envelope into ~4 ms RMS frames
        hop_ms = 4.0
        hop_n = max(1, int(round(fs * hop_ms / 1000.0)))
        n_frames = env_full.size // hop_n
        if n_frames < 10:
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                status="NO_SIGNAL",
                warnings=["Capture too short for Morse envelope extraction."],
            )
        framed = env_full[: n_frames * hop_n].reshape(n_frames, hop_n)
        env = np.sqrt(np.mean(framed ** 2, axis=1))
        thr = _otsu_threshold(env)
        keyed = env >= thr

        # Check keying duty cycle sanity (CW typically 15%..75%)
        duty = float(np.mean(keyed))
        runs = _extract_runs(keyed, hop_ms=hop_ms)
        # Drop leading/trailing silence
        while runs and not runs[0][0]:
            runs.pop(0)
        while runs and not runs[-1][0]:
            runs.pop()

        on_durs = np.array([d for is_on, d in runs if is_on and d >= 16.0], dtype=np.float32)
        if on_durs.size < 2:
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                status="NO_SIGNAL",
                detected_params={"tone_hz": round(tone_hz, 1), "peak_snr_db": round(peak_snr_db, 1)},
                warnings=["Insufficient Morse keying transitions detected."],
            )

        dit_ms = _estimate_dit_ms(on_durs)
        wpm = 1200.0 / max(dit_ms, 10.0)
        dit_dah_split = 2.0 * dit_ms
        char_gap_thr = 2.0 * dit_ms
        word_gap_thr = 5.0 * dit_ms

        chars: List[str] = []
        cur_symbols: List[str] = []
        morse_tokens: List[str] = []
        valid_count = 0
        total_count = 0

        for is_on, dur_ms in runs:
            if dur_ms < 12.0:
                continue
            if is_on:
                cur_symbols.append("." if dur_ms < dit_dah_split else "-")
            else:
                if dur_ms >= char_gap_thr and cur_symbols:
                    tok = "".join(cur_symbols)
                    morse_tokens.append(tok)
                    total_count += 1
                    ch = MORSE_DECODE_MAP.get(tok, "?")
                    if ch != "?":
                        valid_count += 1
                    chars.append(ch)
                    cur_symbols = []
                if dur_ms >= word_gap_thr and chars and chars[-1] != " ":
                    chars.append(" ")

        if cur_symbols:
            tok = "".join(cur_symbols)
            morse_tokens.append(tok)
            total_count += 1
            ch = MORSE_DECODE_MAP.get(tok, "?")
            if ch != "?":
                valid_count += 1
            chars.append(ch)

        text = "".join(chars).strip()
        valid_ratio = (valid_count / total_count) if total_count > 0 else 0.0
        snr_score = float(np.clip((peak_snr_db - 6.0) / 20.0, 0.0, 1.0))
        duty_score = 1.0 if 0.12 <= duty <= 0.75 else 0.35
        conf = float(np.clip(0.55 * valid_ratio + 0.30 * snr_score + 0.15 * duty_score, 0.0, 0.99))

        return DecodeResult(
            protocol=self.name,
            decoded_text=text,
            confidence=conf,
            verified_crc=False,
            status="ESTIMATED_UNVERIFIED" if text else "NO_SIGNAL",
            detected_params={
                "tone_hz": round(tone_hz, 1),
                "dit_ms": round(dit_ms, 1),
                "wpm": round(wpm, 1),
                "peak_snr_db": round(peak_snr_db, 1),
                "duty_cycle": round(duty, 3),
                "valid_symbol_ratio": round(valid_ratio, 3),
            },
            raw_bits=" ".join(morse_tokens),
        )
