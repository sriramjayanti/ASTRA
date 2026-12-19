"""
Path A: Rapid Triage Engine (Target <= 10 seconds per detected burst).

Executes SignalInvestigationEngine + cached Modulation Fusion + Symbol Rate
Estimation on automatically detected bursts without waiting for Path B full recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import time
from typing import Any, Dict, List, Optional
import numpy as np

from phase2.investigation.engine import SignalInvestigationEngine, SignalProfile
from phase2.streaming.burst_queue import DetectedBurst


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TriageResult:
    burst_id: str
    source_id: str
    sample_rate_hz: float
    center_freq_hz: float
    sample_count: int
    duration_ms: float
    estimated_modulation: str
    top_k_modulations: List[Dict[str, Any]]
    estimated_symbol_rate_hz: float
    top_k_symbol_rates: List[Dict[str, Any]]
    estimated_cfo_hz: float
    estimated_snr_db: float
    bandwidth_hz: float
    confidence: float
    is_ood_unknown: bool
    triage_latency_ms: float
    within_10s_sla: bool
    status: str = "TRIAGE_READY"
    timestamp_utc: str = field(default_factory=_utc_now)
    profile: Optional[SignalProfile] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.profile is not None:
            d["profile"] = self.profile.to_dict()
        return d


class RapidTriageEngine:
    """
    Fast Path A triage engine reusing ASTRA's cached AI & DSP estimators.
    """

    def __init__(self, device: str = "cpu", top_k: int = 3) -> None:
        self.device = str(device)
        self.top_k = int(top_k)
        self.investigator = SignalInvestigationEngine()
        self._fusion_engine: Any = None
        self._sr_engine: Any = None
        self._rf_engine: Any = None

    def _get_fusion(self) -> Any:
        if self._fusion_engine is None:
            from astra_fusion.src.inference import ASTRAFusionEngine

            self._fusion_engine = ASTRAFusionEngine(top_k=max(3, self.top_k), device=self.device)
        return self._fusion_engine

    def _get_sr(self) -> Any:
        if self._sr_engine is None:
            from astra_symbol_rate.src.inference import SymbolRateEstimator

            self._sr_engine = SymbolRateEstimator(top_k=max(3, self.top_k))
        return self._sr_engine

    def _get_rf(self) -> Any:
        if self._rf_engine is None:
            from astra_random_forest.src.inference import RandomForestSupportEngine

            eng = RandomForestSupportEngine()
            # Force n_jobs=1 on loaded sklearn estimators to eliminate joblib spawn latency
            for attr in ("family_clf", "quality_clf", "model", "clf"):
                clf = getattr(eng, attr, None)
                if clf is not None and hasattr(clf, "n_jobs"):
                    try:
                        clf.n_jobs = 1
                    except Exception:
                        pass
            self._rf_engine = eng
        return self._rf_engine

    def warmup(self) -> None:
        """Pre-loads models so burst triage latency stays well under 10s."""
        self._get_fusion()
        self._get_sr()
        self._get_rf()

    def triage_burst(self, burst: DetectedBurst) -> TriageResult:
        """Runs Path A triage on a DetectedBurst and returns TriageResult."""
        t0 = time.perf_counter()

        iq = np.asarray(burst.samples, dtype=np.complex64)
        fs = float(burst.sample_rate_hz)

        # 1. Investigation & Spectral DSP (SNR, OBW, CFO, flatness)
        profile = self.investigator.investigate(
            iq_data=iq,
            sample_rate_hz=fs,
            capture_id=burst.source_id,
            burst_id=burst.burst_id,
        )

        # Normalize the DETECTED active burst (never prefix noise!) for AI/DSP
        burst_slice = iq[profile.burst_start : profile.burst_end]
        if len(burst_slice) < 256:
            burst_slice = iq
        iq_c = burst_slice - np.mean(burst_slice)
        rms = float(np.sqrt(np.mean(np.abs(iq_c) ** 2)) + 1e-12)
        iq_norm = (iq_c / rms).astype(np.complex64)

        # 2. RF Family & Quality
        rf_family = "UNKNOWN"
        rf_conf = 0.0
        rf_probs: Dict[str, float] = {}
        rf_quality: Dict[str, Any] = {}
        try:
            rf = self._get_rf()
            rf_res = rf.predict_family(iq_norm[:4096], sample_rate_hz=fs)
            rf_family = str(rf_res.get("predicted_family", "UNKNOWN"))
            rf_conf = float(rf_res.get("confidence", 0.0))
            rf_probs = dict(rf_res.get("probabilities", {}))
            q_res = rf.predict_quality(iq_norm[:4096], sample_rate_hz=fs)
            rf_quality = dict(q_res.get("quality_evidence", {}))
        except Exception:
            pass

        # 3. Modulation AI Fusion (multi-window burst averaging when burst >= 4096)
        from astra_config.classes import normalize_modulation_name
        from astra_modulation_v2.class_schema import MODULATION_FAMILIES_V2

        mod_top_k: List[Dict[str, Any]] = []
        pred_mod = "UNKNOWN"
        mod_conf = 0.0
        try:
            fusion = self._get_fusion()
            n_norm = len(iq_norm)
            if n_norm >= 4096:
                win_starts = [0, max(0, (n_norm - 2048) // 2), max(0, n_norm - 2048)]
            else:
                win_starts = [0]

            agg_probs: Dict[str, float] = {}
            for ws in win_starts:
                seg = iq_norm[ws : ws + 2048]
                if len(seg) < 2048:
                    seg = np.pad(seg, (0, 2048 - len(seg)))
                fp = fusion.predict(seg)
                for c in fp.top_k[:5]:
                    if isinstance(c, dict):
                        cname = normalize_modulation_name(str(c.get("class_name", c.get("class", "UNKNOWN"))))
                        cprob = float(c.get("probability", c.get("prob", 0.0)))
                    else:
                        cname = normalize_modulation_name(str(getattr(c, "class_name", getattr(c, "class", "UNKNOWN"))))
                        cprob = float(getattr(c, "probability", 0.0))
                    agg_probs[cname] = agg_probs.get(cname, 0.0) + cprob / len(win_starts)

            # Optional RF family boost
            boosted: List[tuple[str, float]] = []
            for cname, prob in agg_probs.items():
                fam = MODULATION_FAMILIES_V2.get(cname, "UNKNOWN")
                if rf_probs and rf_conf >= 0.50:
                    fam_p = float(rf_probs.get("UNKNOWN" if fam == "NON_TARGET" else fam, 0.25))
                    prob = prob * (0.75 + 0.50 * fam_p)
                boosted.append((cname, prob))
            tot = sum(p for _, p in boosted) or 1.0
            boosted = sorted(((c, p / tot) for c, p in boosted), key=lambda x: x[1], reverse=True)
            if boosted:
                pred_mod, mod_conf = boosted[0][0], float(boosted[0][1])
                mod_top_k = [{"class": c, "probability": round(float(p), 4)} for c, p in boosted[: self.top_k]]
        except Exception:
            pass

        # 4. Symbol Rate Estimation
        pred_baud = 0.0
        sr_top_k: List[Dict[str, Any]] = []
        try:
            sr = self._get_sr()
            sr_res = sr.estimate(iq_norm[: min(len(iq_norm), 16384)], sample_rate_hz=fs)
            pred_baud = float(getattr(sr_res, "best_symbol_rate_hz", getattr(sr_res, "estimated_baud", 0.0)))
            # SymbolRatePrediction exposes ranked candidates on `.top_k` as dicts
            # with keys rate_hz / score / samples_per_symbol.  Older code looked
            # for `.top_candidates` and `symbol_rate_hz`, which silently produced
            # an empty XGBoost candidate list and hid the real estimator output.
            raw_top = list(getattr(sr_res, "top_k", None) or getattr(sr_res, "top_candidates", []) or [])
            for c in raw_top[: self.top_k]:
                if isinstance(c, dict):
                    sr_top_k.append({
                        "symbol_rate_hz": round(float(c.get("rate_hz", c.get("symbol_rate_hz", c.get("baud", 0.0)))), 2),
                        "samples_per_symbol": round(float(c.get("samples_per_symbol", 0.0)), 3),
                        "probability": round(float(c.get("probability", c.get("score", 0.0))), 4),
                    })
                else:
                    sr_top_k.append({
                        "symbol_rate_hz": round(float(getattr(c, "rate_hz", getattr(c, "symbol_rate_hz", getattr(c, "baud", 0.0)))), 2),
                        "samples_per_symbol": round(float(getattr(c, "samples_per_symbol", 0.0)), 3),
                        "probability": round(float(getattr(c, "probability", getattr(c, "score", 0.0))), 4),
                    })
            if not sr_top_k and pred_baud > 0:
                sr_top_k = [{"symbol_rate_hz": round(pred_baud, 2), "probability": round(float(getattr(sr_res, "confidence", 0.5)), 4)}]
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("RapidTriage symbol rate failed: %s", exc)

        self.investigator.update_with_hypotheses(
            profile,
            modulation_top_k=mod_top_k,
            symbol_rate_top_k=sr_top_k,
            rf_family=rf_family,
            rf_confidence=rf_conf,
            quality_flags=rf_quality,
        )

        # Use burst.estimated_snr_db if investigator SNR is lower (e.g. burst-only crop)
        final_snr = max(float(profile.snr_db), float(burst.estimated_snr_db))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return TriageResult(
            burst_id=burst.burst_id,
            source_id=burst.source_id,
            sample_rate_hz=fs,
            center_freq_hz=float(burst.center_freq_hz),
            sample_count=len(iq),
            duration_ms=round((len(iq) / max(1.0, fs)) * 1000.0, 2),
            estimated_modulation="UNKNOWN" if profile.is_ood_unknown else pred_mod,
            top_k_modulations=mod_top_k,
            estimated_symbol_rate_hz=round(pred_baud, 2),
            top_k_symbol_rates=sr_top_k,
            estimated_cfo_hz=round(float(profile.cfo_hz), 2),
            estimated_snr_db=round(final_snr, 2),
            bandwidth_hz=round(float(profile.bandwidth_hz), 2),
            confidence=round(float(mod_conf), 4),
            is_ood_unknown=bool(profile.is_ood_unknown),
            triage_latency_ms=round(latency_ms, 2),
            within_10s_sla=latency_ms <= 10_000.0,
            profile=profile,
        )
