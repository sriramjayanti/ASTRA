"""
Modulation Capability Registry (L1-L7).

Discovers supported modulation schemes dynamically from ASTRA's existing
class registries, demodulation mappings, and synthetic generators without
hardcoding a fixed 8-modulation list.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
from typing import Any, Dict, List, Optional, Set


@dataclass
class ModulationCapabilitySpec:
    canonical_name: str
    family: str
    order: int
    bits_per_symbol: int
    aliases: List[str] = field(default_factory=list)
    l1_synthetic_gen: bool = False
    l2_classification: bool = False
    l3_param_estimation: bool = True
    l4_sync_supported: bool = False
    l5_demod_supported: bool = False
    l6_soft_llr_supported: bool = False
    l7_verified_e2e_crc: bool = False
    sync_route: str = "unknown"
    demod_route: str = "unknown"
    known_limitations: str = ""

    @property
    def max_level(self) -> int:
        if self.l7_verified_e2e_crc:
            return 7
        if self.l6_soft_llr_supported:
            return 6
        if self.l5_demod_supported:
            return 5
        if self.l4_sync_supported:
            return 4
        if self.l3_param_estimation:
            return 3
        if self.l2_classification:
            return 2
        if self.l1_synthetic_gen:
            return 1
        return 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["max_level"] = self.max_level
        return d


_FAMILY_META: Dict[str, tuple[str, int, str, str]] = {
    "2-FSK": ("FSK", 2, "fsk", "fsk"),
    "4-FSK": ("FSK", 4, "fsk", "fsk"),
    "MSK": ("CPM", 2, "fsk", "msk"),
    "BPSK": ("PSK", 2, "psk", "linear"),
    "QPSK": ("PSK", 4, "psk", "linear"),
    "8PSK": ("PSK", 8, "psk", "linear"),
    "16PSK": ("PSK", 16, "psk", "linear"),
    "DQPSK": ("PSK", 4, "psk", "differential"),
    "16QAM": ("QAM", 16, "qam", "linear"),
    "32QAM": ("QAM", 32, "qam", "linear"),
    "64QAM": ("QAM", 64, "qam", "linear"),
    "256QAM": ("QAM", 256, "qam", "linear"),
    "4-ASK": ("ASK", 4, "ask", "linear"),
    "8-ASK": ("ASK", 8, "ask", "linear"),
    "OOK": ("ASK", 2, "ask", "linear"),
}


class ModulationCapabilityRegistry:
    """
    Dynamic registry mapping every known modulation scheme to its true
    L1-L7 engineering capability level.
    """

    def __init__(self) -> None:
        self._specs: Dict[str, ModulationCapabilitySpec] = {}
        self._alias_map: Dict[str, str] = {}
        self._discover()

    def _discover(self) -> None:
        from astra_config.classes import MODULATION_ALIASES, TRAINED_MODULATION_CLASSES_V2
        from astra_demodulation.src.mappings import CANONICAL_CONSTELLATIONS
        from astra_synthetic.modulation import BUILTIN_MODULATION_PROFILES

        synth_keys: Set[str] = {k.lower() for k in BUILTIN_MODULATION_PROFILES.keys()}
        demod_keys: Set[str] = {k.upper().replace("-", "") for k in CANONICAL_CONSTELLATIONS.keys()}

        for canon in TRAINED_MODULATION_CLASSES_V2:
            norm = canon.upper().replace("-", "")
            fam, order, sync_rt, demod_rt = _FAMILY_META.get(canon, ("UNKNOWN", 0, "unknown", "unknown"))
            bps = int(round(math.log2(order))) if order >= 2 else 0

            has_synth = any(sk.startswith(norm.lower()) for sk in synth_keys)
            has_demod = (norm in demod_keys) or (fam in {"FSK", "CPM"}) or (canon == "DQPSK")
            has_sync = has_demod
            has_llr = has_demod and canon not in {"DQPSK", "256QAM"}

            limitation = ""
            if not has_synth:
                limitation = "No built-in astra_synthetic modulation profile yet"
            elif fam == "ASK":
                limitation = "Needs envelope AGC loop tuning"

            aliases = sorted({k for k, v in MODULATION_ALIASES.items() if v == canon})
            spec = ModulationCapabilitySpec(
                canonical_name=canon,
                family=fam,
                order=order,
                bits_per_symbol=bps,
                aliases=aliases,
                l1_synthetic_gen=has_synth,
                l2_classification=True,
                l3_param_estimation=True,
                l4_sync_supported=has_sync,
                l5_demod_supported=has_demod,
                l6_soft_llr_supported=has_llr,
                l7_verified_e2e_crc=False,
                sync_route=sync_rt,
                demod_route=demod_rt,
                known_limitations=limitation,
            )
            self.register(spec)

        # Explicitly register UNKNOWN / OOD sentinel (never a generator class)
        self.register(
            ModulationCapabilitySpec(
                canonical_name="UNKNOWN",
                family="OOD",
                order=0,
                bits_per_symbol=0,
                aliases=["noise", "awgn", "cw", "chirp", "ood", "unknown"],
                l1_synthetic_gen=False,
                l2_classification=True,
                l3_param_estimation=False,
                l4_sync_supported=False,
                l5_demod_supported=False,
                l6_soft_llr_supported=False,
                l7_verified_e2e_crc=False,
                sync_route="none",
                demod_route="none",
                known_limitations="Negative/OOD sentinel; excluded from recovery",
            )
        )

    def register(self, spec: ModulationCapabilitySpec) -> None:
        self._specs[spec.canonical_name] = spec
        self._alias_map[spec.canonical_name.lower()] = spec.canonical_name
        self._alias_map[spec.canonical_name.lower().replace("-", "")] = spec.canonical_name
        for a in spec.aliases:
            self._alias_map[a.lower()] = spec.canonical_name

    def normalize(self, name: str) -> str:
        key = str(name or "").strip().lower()
        return self._alias_map.get(key, self._alias_map.get(key.replace("-", ""), "UNKNOWN"))

    def get(self, name: str) -> Optional[ModulationCapabilitySpec]:
        canon = self.normalize(name)
        return self._specs.get(canon)

    def list_all(self, include_unknown: bool = False) -> List[ModulationCapabilitySpec]:
        return [s for k, s in self._specs.items() if include_unknown or k != "UNKNOWN"]

    def list_eligible(self, min_level: int = 5, require_synthetic: bool = True) -> List[ModulationCapabilitySpec]:
        out: List[ModulationCapabilitySpec] = []
        for s in self.list_all(include_unknown=False):
            if s.max_level >= min_level and (not require_synthetic or s.l1_synthetic_gen):
                out.append(s)
        return out

    def mark_e2e_verified(self, name: str, verified: bool = True) -> None:
        spec = self.get(name)
        if spec is not None and spec.canonical_name != "UNKNOWN":
            spec.l7_verified_e2e_crc = bool(verified)

    def summary_table(self) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in self.list_all(include_unknown=True)]
