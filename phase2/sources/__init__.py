"""Signal acquisition sources for R1 (KiwiSDR wss:// + Declared HTTPS SigMF / OTA replay)."""

from .base import IQChunk, SignalSource
from .kiwisdr_client import KiwiSDRConfig, KiwiSDRStreamSource, parse_kiwi_snd_packet
from .ota_sigmf_source import DeclaredOTASource, PRESET_R1_TRANSMISSIONS

__all__ = [
    "DeclaredOTASource",
    "IQChunk",
    "KiwiSDRConfig",
    "KiwiSDRStreamSource",
    "PRESET_R1_TRANSMISSIONS",
    "SignalSource",
    "parse_kiwi_snd_packet",
]
