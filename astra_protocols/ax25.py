"""AX.25 (HDLC / APRS / CubeSat) link-layer decoder with NRZI, bit-unstuffing, and CRC-16-X.25."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .base import DecodeResult, ProtocolDecoder, SignalContext

FLAG_BYTE = 0x7E  # 01111110


def crc16_x25(data: bytes) -> int:
    """Compute CRC-16-X.25 (CCITT reflected, poly 0x8408, init 0xFFFF, xorout 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x8408
            else:
                crc >>= 1
    return (crc ^ 0xFFFF) & 0xFFFF


def _encode_callsign(call: str, ssid: int = 0, last: bool = False) -> bytes:
    padded = call.upper().ljust(6)[:6]
    out = bytearray([(ord(c) << 1) & 0xFE for c in padded])
    ctrl = 0x60 | ((ssid & 0x0F) << 1) | (1 if last else 0)
    out.append(ctrl)
    return bytes(out)


def _decode_callsign(raw7: bytes) -> Tuple[str, int]:
    call = "".join(chr((b >> 1) & 0x7F) for b in raw7[:6]).strip()
    ssid = (raw7[6] >> 1) & 0x0F
    return call, ssid


def encode_ax25_nrzi_bits(dst: str, src: str, info: str, dst_ssid: int = 0, src_ssid: int = 0) -> np.ndarray:
    """Build valid HDLC-framed, bit-stuffed, NRZI-encoded AX.25 UI frame bits."""
    frame = _encode_callsign(dst, dst_ssid, False) + _encode_callsign(src, src_ssid, True)
    frame += bytes([0x03, 0xF0]) + info.encode("ascii", errors="replace")
    fcs = crc16_x25(frame)
    frame += bytes([fcs & 0xFF, (fcs >> 8) & 0xFF])

    # LSB-first bit stuffing
    raw_bits: List[int] = []
    for _ in range(4):
        for i in range(8):
            raw_bits.append((FLAG_BYTE >> i) & 1)
    ones = 0
    for byte in frame:
        for i in range(8):
            b = (byte >> i) & 1
            raw_bits.append(b)
            if b == 1:
                ones += 1
                if ones == 5:
                    raw_bits.append(0)
                    ones = 0
            else:
                ones = 0
    for _ in range(4):
        for i in range(8):
            raw_bits.append((FLAG_BYTE >> i) & 1)

    # NRZI encode: bit '0' toggles level, bit '1' keeps level
    nrzi: List[int] = []
    state = 1
    for b in raw_bits:
        if b == 0:
            state ^= 1
        nrzi.append(state)
    return np.array(nrzi, dtype=np.uint8)


def decode_ax25_from_nrzi_bits(nrzi_bits: np.ndarray) -> List[Tuple[str, str, str, int]]:
    """Decode all CRC-16-X.25-verified AX.25 frames from NRZI bitstream."""
    if nrzi_bits.size < 160:
        return []
    # NRZI decode: transition = 0, no transition = 1
    bits = (nrzi_bits[1:] == nrzi_bits[:-1]).astype(np.uint8)
    flag_pat = np.array([(FLAG_BYTE >> i) & 1 for i in range(8)], dtype=np.uint8)

    # Split bitstream on 0x7E HDLC flags
    flag_pos: List[int] = []
    for i in range(0, bits.size - 7):
        if np.array_equal(bits[i : i + 8], flag_pat):
            flag_pos.append(i)

    frames: List[Tuple[str, str, str, int]] = []
    for a, b in zip(flag_pos[:-1], flag_pos[1:]):
        seg = bits[a + 8 : b]
        if seg.size < 144:  # min AX.25 frame (14 addr + 2 ctrl/pid + 2 fcs = 18 bytes)
            continue
        # Bit-unstuff (remove 0 after five consecutive 1s)
        unstuffed: List[int] = []
        ones = 0
        skip = False
        abort = False
        for bit in seg.tolist():
            if skip:
                skip = False
                if bit == 1:
                    abort = True
                    break
                continue
            unstuffed.append(bit)
            if bit == 1:
                ones += 1
                if ones == 5:
                    skip = True
                    ones = 0
            else:
                ones = 0
        if abort or len(unstuffed) < 144:
            continue
        n_bytes = len(unstuffed) // 8
        raw = bytearray()
        for k in range(n_bytes):
            val = 0
            for j in range(8):
                val |= unstuffed[k * 8 + j] << j
            raw.append(val)
        body = bytes(raw[:-2])
        rx_fcs = raw[-2] | (raw[-1] << 8)
        if crc16_x25(body) != rx_fcs:
            continue
        dst, dst_ssid = _decode_callsign(body[0:7])
        src, src_ssid = _decode_callsign(body[7:14])
        # Advance past optional digipeater addresses (extension bit LSB==1 ends addr field)
        pos = 14
        while pos + 7 <= len(body) and (body[pos - 1] & 1) == 0:
            pos += 7
        info_bytes = body[pos + 2 :] if pos + 2 <= len(body) else b""
        info_text = info_bytes.decode("utf-8", errors="replace").strip()
        dst_s = f"{dst}-{dst_ssid}" if dst_ssid else dst
        src_s = f"{src}-{src_ssid}" if src_ssid else src
        frames.append((src_s, dst_s, info_text, rx_fcs))
    return frames


class AX25Decoder(ProtocolDecoder):
    """AX.25 AFSK1200 (Bell 202: 1200/2200 Hz, 1200 baud) HDLC + CRC-16-X.25 decoder."""

    name = "AX25"
    description = "AX.25 packet radio (HDLC 0x7E, NRZI, bit-unstuffing, CRC-16-X.25)"
    family = "2-FSK/AFSK"
    supports_crc = True

    def decode(self, ctx: SignalContext) -> DecodeResult:
        fs = ctx.sample_rate_hz
        x = ctx.as_real_audio()
        baud = 1200.0
        sps = fs / baud
        if sps < 2.0 or x.size < int(sps * 160):
            return DecodeResult(
                protocol=self.name,
                decoded_text="",
                confidence=0.0,
                verified_crc=False,
                status="NO_SIGNAL",
                warnings=["Signal too short or sample rate too low for AX.25 AFSK1200."],
            )
        # Bell 202 tones: 1200 Hz (mark) and 2200 Hz (space)
        t = np.arange(x.size, dtype=np.float64) / fs
        win_n = max(2, int(round(sps * 0.7)))
        kernel = np.ones(win_n, dtype=np.float64) / float(win_n)

        def _env(freq: float) -> np.ndarray:
            bb = x.astype(np.float64) * np.exp(-1j * 2.0 * np.pi * freq * t)
            re = np.convolve(bb.real, kernel, mode="same")
            im = np.convolve(bb.imag, kernel, mode="same")
            return np.hypot(re, im)

        diff = _env(1200.0) - _env(2200.0)
        for ph in range(4):
            off = int(round((ph / 4.0) * sps))
            idxs = np.arange(off, diff.size, sps).astype(np.int64)
            nrzi = (diff[idxs] >= 0.0).astype(np.uint8)
            frames = decode_ax25_from_nrzi_bits(nrzi)
            if frames:
                src, dst, info, fcs = frames[0]
                return DecodeResult(
                    protocol=self.name,
                    decoded_text=f"{src}>{dst}: {info}",
                    confidence=0.99,
                    verified_crc=True,
                    status="CRC_PASS",
                    detected_params={
                        "baud": baud,
                        "frame_count": len(frames),
                        "src": src,
                        "dst": dst,
                        "fcs_hex": f"0x{fcs:04X}",
                    },
                )
        return DecodeResult(
            protocol=self.name,
            decoded_text="",
            confidence=0.0,
            verified_crc=False,
            status="NO_SIGNAL",
            warnings=["No CRC-16-X.25 verified AX.25 frames found."],
        )
