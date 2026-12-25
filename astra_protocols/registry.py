"""Registry for pluggable ASTRA protocol decoders."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from .base import DecodeResult, ProtocolDecoder, SignalContext


class ProtocolRegistry:
    """Maintains registered ProtocolDecoder plugins and runs ranked blind decoding."""

    def __init__(self) -> None:
        self._decoders: Dict[str, ProtocolDecoder] = {}

    def register(self, decoder: ProtocolDecoder) -> None:
        key = decoder.name.strip().upper()
        self._decoders[key] = decoder

    def get(self, name: str) -> Optional[ProtocolDecoder]:
        return self._decoders.get(name.strip().upper())

    def list_protocols(self) -> List[str]:
        return sorted(self._decoders.keys())

    def decode_with(self, name: str, ctx: SignalContext) -> DecodeResult:
        dec = self.get(name)
        if dec is None:
            raise KeyError(f"Protocol decoder '{name}' is not registered. Available: {self.list_protocols()}")
        return dec.decode(ctx)

    def decode_all(
        self,
        ctx: SignalContext,
        protocols: Optional[Iterable[str]] = None,
    ) -> List[DecodeResult]:
        """Run all (or selected) eligible decoders and return results ranked by confidence."""
        selected = (
            [self._decoders[p.strip().upper()] for p in protocols if p.strip().upper() in self._decoders]
            if protocols is not None
            else list(self._decoders.values())
        )
        results: List[DecodeResult] = []
        for dec in selected:
            if not dec.can_attempt(ctx):
                continue
            try:
                res = dec.decode(ctx)
            except Exception as exc:
                res = DecodeResult(
                    protocol=dec.name,
                    decoded_text="",
                    confidence=0.0,
                    status="ERROR",
                    warnings=[f"{type(exc).__name__}: {exc}"],
                )
            results.append(res)
        results.sort(key=lambda r: (r.verified_crc, r.confidence, len(r.decoded_text.strip())), reverse=True)
        return results

    def auto_decode(self, ctx: SignalContext) -> Optional[DecodeResult]:
        """Return the highest-confidence decode result across registered plugins."""
        ranked = self.decode_all(ctx)
        return ranked[0] if ranked else None


def build_default_registry() -> ProtocolRegistry:
    """Create a ProtocolRegistry preloaded with CW, RTTY, PSK31, AFSK/ASCII, POCSAG, and AX.25."""
    from .afsk_ascii import AFSKASCIIDecoder
    from .ax25 import AX25Decoder
    from .cw_morse import CWMorseDecoder
    from .pocsag import POCSAGDecoder
    from .psk31 import PSK31Decoder
    from .rtty import RTTYDecoder

    reg = ProtocolRegistry()
    reg.register(CWMorseDecoder())
    reg.register(RTTYDecoder())
    reg.register(PSK31Decoder())
    reg.register(AFSKASCIIDecoder())
    reg.register(POCSAGDecoder())
    reg.register(AX25Decoder())
    return reg
