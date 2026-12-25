"""POCSAG (2-FSK paging protocol) decoder plugin with BCH(31,21) + even parity check."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from .base import DecodeResult, ProtocolDecoder, SignalContext

POCSAG_SYNC = 0x7CD215D8
POCSAG_IDLE = 0x7A89C197
POCSAG_BCH_GEN = 0x769  # x^10 + x^9 + x^8 + x^6 + x^5 + x^3 + 1
POCSAG_BAUDS = (512.0, 1200.0, 2400.0)


def pocsag_bch_encode(info21: int) -> int:
    """Encode 21-bit POCSAG information field into 32-bit codeword (BCH(31,21) + even parity)."""
    cw = (info21 & 0x1FFFFF) << 10
    rem = cw
    for i in range(30, 9, -1):
        if rem & (1 << i):
            rem ^= POCSAG_BCH_GEN << (i - 10)
    cw31 = cw | (rem & 0x3FF)
    parity = bin(cw31).count("1") & 1
    return (cw31 << 1) | parity


def pocsag_bch_check(cw32: int) -> bool:
    """Verify exact BCH(31,21) syndrome == 0 and even parity over all 32 bits."""
    if bin(cw32 & 0xFFFFFFFF).count("1") & 1:
        return False
    rem = (cw32 >> 1) & 0x7FFFFFFF
    for i in range(30, 9, -1):
        if rem & (1 << i):
            rem ^= POCSAG_BCH_GEN << (i - 10)
    return (rem & 0x3FF) == 0


def encode_pocsag_bits(address: int, message: str, func: int = 3) -> np.ndarray:
    """Build a valid POCSAG preamble + sync + 1 batch (16 codewords) for testing."""
    words: List[int] = [0xAAAAAAAA] * 18  # >= 576-bit alternating preamble
    batch = [POCSAG_SYNC]
    # Insert idle codewords up to the frame slot dictated by address & 7
    slot = address & 0x7
    for _ in range(slot * 2):
        batch.append(POCSAG_IDLE)
    addr_info = ((address >> 3) & 0x3FFFF) << 2 | (func & 0x3)  # bit20=0 (address codeword)
    batch.append(pocsag_bch_encode(addr_info))

    # Pack 7-bit ASCII (LSB first) into 20-bit message codeword payloads
    msg_bits: List[int] = []
    for ch in message:
        val = ord(ch) & 0x7F
        for i in range(7):
            msg_bits.append((val >> i) & 1)
    while len(msg_bits) % 20 != 0:
        msg_bits.append(0)
    for k in range(0, len(msg_bits), 20):
        payload20 = 0
        for b in msg_bits[k : k + 20]:
            payload20 = (payload20 << 1) | b
        msg_info = (1 << 20) | payload20
        batch.append(pocsag_bch_encode(msg_info))
    while len(batch) < 17:
        batch.append(POCSAG_IDLE)
    words.extend(batch[:17])

    bits: List[int] = []
    for w in words:
        for i in range(31, -1, -1):
            bits.append((w >> i) & 1)
    return np.array(bits, dtype=np.uint8)


def _decode_pocsag_bits(bits: np.ndarray) -> Tuple[str, int, int, Optional[int]]:
    """Scan bitstream for POCSAG sync 0x7CD215D8 and decode BCH-verified alpha messages."""
    n = bits.size
    if n < 32 * 17:
        return "", 0, 0, None

    best_text = ""
    best_ok = 0
    best_tot = 0
    best_addr: Optional[int] = None

    sync_val = POCSAG_SYNC
    for invert in (False, True):
        b = (1 - bits) if invert else bits
        # Rolling 32-bit shift register sync search (exact match)
        reg = 0
        idx = 0
        while idx < n:
            reg = ((reg << 1) | int(b[idx])) & 0xFFFFFFFF
            if idx >= 31 and reg == sync_val:
                start = idx + 1
                msg_bits: List[int] = []
                ok_cw = 0
                tot_cw = 0
                cur_addr: Optional[int] = None
                for k in range(16):
                    off = start + k * 32
                    if off + 32 > n:
                        break
                    cw = 0
                    for j in range(32):
                        cw = (cw << 1) | int(b[off + j])
                    if cw == POCSAG_IDLE:
                        continue
                    tot_cw += 1
                    if not pocsag_bch_check(cw):
                        continue
                    ok_cw += 1
                    info21 = (cw >> 11) & 0x1FFFFF
                    if (info21 & (1 << 20)) == 0:
                        frame_slot = k // 2
                        cur_addr = ((info21 >> 2) << 3) | (frame_slot & 0x7)
                    else:
                        payload20 = info21 & 0xFFFFF
                        for j in range(19, -1, -1):
                            msg_bits.append((payload20 >> j) & 1)
                chars: List[str] = []
                for j in range(0, len(msg_bits) - 6, 7):
                    ch_val = 0
                    for bit_i in range(7):
                        ch_val |= msg_bits[j + bit_i] << bit_i
                    if 32 <= ch_val <= 126:
                        chars.append(chr(ch_val))
                text = "".join(chars).strip()
                if ok_cw > best_ok or (ok_cw == best_ok and len(text) > len(best_text)):
                    best_ok = ok_cw
                    best_tot = tot_cw
                    best_text = text
                    best_addr = cur_addr
            idx += 1

    return best_text, best_ok, best_tot, best_addr


class POCSAGDecoder(ProtocolDecoder):
    """POCSAG 2-FSK paging decoder with BCH(31,21) + even parity verification."""

    name = "POCSAG"
    description = "POCSAG paging (2-FSK 512/1200/2400 baud, BCH(31,21) + even parity)"
    family = "2-FSK"
    supports_crc = True

    def decode(self, ctx: SignalContext) -> DecodeResult:
        fs = ctx.sample_rate_hz
        z = ctx.as_complex_baseband()
        # Instantaneous frequency discriminator dphi/dt
        if z.size < 256:
            return DecodeResult(protocol=self.name, decoded_text="", confidence=0.0, status="NO_SIGNAL")
        inst_f = np.angle(z[1:] * np.conj(z[:-1])).astype(np.float32)
        inst_f = inst_f - float(np.median(inst_f))

        best: Tuple[str, int, int, Optional[int], float] = ("", 0, 0, None, 0.0)
        for baud in POCSAG_BAUDS:
            sps = fs / baud
            if sps < 2.0 or inst_f.size < int(sps * 64):
                continue
            win = max(1, int(round(sps * 0.7)))
            if win > 1:
                k = np.ones(win, dtype=np.float32) / float(win)
                filt = np.convolve(inst_f, k, mode="same")
            else:
                filt = inst_f
            # Probe 4 timing phases
            for ph in range(4):
                off = int(round((ph / 4.0) * sps))
                idxs = np.arange(off, filt.size, sps).astype(np.int64)
                bits = (filt[idxs] < 0.0).astype(np.uint8)  # POCSAG: +shift=0, -shift=1
                text, ok_cw, tot_cw, addr = _decode_pocsag_bits(bits)
                if ok_cw > best[1] or (ok_cw == best[1] and len(text) > len(best[0])):
                    best = (text, ok_cw, tot_cw, addr, baud)

        text, ok_cw, tot_cw, addr, baud = best
        verified = bool(ok_cw > 0 and tot_cw > 0 and ok_cw == tot_cw and text)
        if not text and ok_cw == 0:
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                verified_crc=False,
                status="NO_SIGNAL",
                warnings=["No valid POCSAG sync word (0x7CD215D8) + BCH(31,21) codewords found."],
            )
        ratio = (ok_cw / tot_cw) if tot_cw > 0 else 0.0
        return DecodeResult(
            protocol=self.name,
            decoded_text=text or f"[POCSAG addr={addr}, {ok_cw}/{tot_cw} BCH OK]",
            confidence=float(np.clip(0.5 + 0.49 * ratio, 0.0, 0.99)),
            verified_crc=verified,
            status="CRC_PASS" if verified else "ESTIMATED_UNVERIFIED",
            detected_params={
                "baud": baud,
                "address": addr,
                "bch_valid_codewords": ok_cw,
                "total_codewords": tot_cw,
            },
        )
