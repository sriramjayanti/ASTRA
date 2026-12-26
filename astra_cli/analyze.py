"""
ASTRA Headless Signal Analyzer (CLI).
Provides end-to-end signal processing and recovery without requiring GUI.
Reads IQ/WAV/SigMF captures, executes Stages 1-14 + Explainability, and outputs structured JSON/text reports.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

_ENGINE_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _cached(key: Tuple[Any, ...], factory: Any) -> Any:
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = factory()
    return _ENGINE_CACHE[key]


def load_iq_file(
    file_path: Path,
    sample_rate_hint: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    Safely loads IQ samples and sample rate from disk.
    Supports .npy, .wav (mono/stereo), .sigmf-data, .sigmf-meta, .iq, and .bin captures.
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"IQ file not found: {file_path}")

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"File is empty: {file_path}")
    if size_bytes > 500 * 1024 * 1024:
        raise ValueError(f"File exceeds maximum allowed size (500 MB): {file_path}")

    suffix = file_path.suffix.lower()
    detected_fs = float(sample_rate_hint) if sample_rate_hint is not None else 192000.0

    # Check sibling .capture.json metadata if present
    cap_meta_path = file_path.with_suffix(".capture.json")
    q_scale: Optional[float] = None
    if cap_meta_path.is_file():
        try:
            cap_meta = json.loads(cap_meta_path.read_text(encoding="utf-8"))
            if sample_rate_hint is None and "sample_rate_hz" in cap_meta:
                detected_fs = float(cap_meta["sample_rate_hz"])
            if "quantization_scale" in cap_meta:
                q_scale = float(cap_meta["quantization_scale"])
        except Exception:
            pass

    if suffix == ".npy":
        data = np.load(str(file_path))
        if np.iscomplexobj(data):
            iq = data.astype(np.complex64).flatten()
        elif data.ndim == 2 and data.shape[0] == 2:
            iq = (data[0] + 1j * data[1]).astype(np.complex64)
        elif data.ndim == 2 and data.shape[1] == 2:
            iq = (data[:, 0] + 1j * data[:, 1]).astype(np.complex64)
        elif data.ndim == 1 and len(data) % 2 == 0:
            iq = (data[0::2] + 1j * data[1::2]).astype(np.complex64)
        else:
            raise ValueError(f"Unsupported numpy IQ array shape: {data.shape}")
        return iq, detected_fs

    if suffix == ".wav":
        from scipy.io import wavfile
        from scipy.signal import hilbert

        fs_wav, wav_data = wavfile.read(str(file_path))
        arr = np.asarray(wav_data)
        if np.issubdtype(arr.dtype, np.integer):
            if arr.dtype == np.uint8:
                # Standard unsigned 8-bit PCM IQ midpoint is 127.5 (zero DC bias)
                arr = (arr.astype(np.float32) - 127.5) / 127.5
            else:
                max_int = float(np.iinfo(arr.dtype).max)
                arr = arr.astype(np.float32) / max_int
        else:
            arr = arr.astype(np.float32)

        if arr.ndim == 1:
            iq_wav = hilbert(arr).astype(np.complex64)
        elif arr.ndim == 2 and arr.shape[1] >= 2:
            iq_wav = (arr[:, 0] + 1j * arr[:, 1]).astype(np.complex64)
        else:
            raise ValueError(f"Unsupported WAV shape: {arr.shape}")

        if q_scale is not None and q_scale > 0:
            iq_wav = (iq_wav / float(q_scale)).astype(np.complex64)
        final_fs = float(sample_rate_hint) if sample_rate_hint is not None else float(fs_wav)
        return iq_wav, final_fs

    if suffix == ".sigmf-meta":
        file_path = file_path.with_suffix(".sigmf-data")
        suffix = ".sigmf-data"

    if suffix == ".sigmf-data":
        meta_path = file_path.with_suffix(".sigmf-meta")
        dtype = np.float32
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                g = meta.get("global", {})
                if sample_rate_hint is None and "core:sample_rate" in g:
                    detected_fs = float(g["core:sample_rate"])
                dt = str(g.get("core:datatype", "cf32_le")).lower()
                if "ci16" in dt:
                    dtype = np.int16
            except Exception:
                pass
        raw = np.fromfile(str(file_path), dtype=dtype).astype(np.float32)
        if dtype == np.int16:
            raw = raw / 32768.0
        if len(raw) < 2:
            raise ValueError(f"Insufficient samples in file: {file_path}")
        return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64), detected_fs

    raw = np.fromfile(str(file_path), dtype=np.float32)
    if len(raw) < 2:
        raise ValueError(f"Insufficient samples in file: {file_path}")
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64), detected_fs


def _extract_candidate_items(top_k_items: List[Any], key_name: str) -> List[Tuple[Any, float]]:
    out: List[Tuple[Any, float]] = []
    for item in top_k_items:
        if isinstance(item, dict):
            val = item.get(key_name, item.get("class", item.get("symbol_rate_hz", item.get("rate_hz"))))
            prob = float(item.get("probability", item.get("score", 0.0)))
        else:
            val = getattr(item, key_name, getattr(item, "class_name", getattr(item, "symbol_rate_hz", getattr(item, "rate_hz", str(item)))))
            prob = float(getattr(item, "probability", getattr(item, "score", 0.0)))
        out.append((val, prob))
    return out


def run_full_pipeline(
    iq_data: np.ndarray,
    sample_rate: float = 192000.0,
    source_name: str = "capture",
    top_k: int = 5,
    device: str = "auto",
    fast_triage: bool = False,
    max_downstream_seconds: float = 20.0,
    config_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes the full ASTRA multi-stage pipeline (Stages 1-14 + Explainability)
    on complex baseband IQ samples and returns structured stage telemetry.
    """
    t0 = time.monotonic()
    n_samples = len(iq_data)
    mean_pwr = float(np.mean(np.abs(iq_data) ** 2))
    pwr_dbfs = 10.0 * np.log10(mean_pwr + 1e-12)

    # Optional centralized config loading
    cfg_bundle: Dict[str, Any] = {}
    if config_dir:
        try:
            from astra_config.loader import load_astra_config
            cfg_bundle = load_astra_config(config_dir) or {}
        except Exception:
            cfg_bundle = {}

    # Stage 1: DSP Preprocessing (DC removal, RMS normalize)
    iq_centered = iq_data - np.mean(iq_data)
    rms = np.sqrt(np.mean(np.abs(iq_centered) ** 2)) + 1e-12
    iq_norm = (iq_centered / rms).astype(np.complex64)
    iq_proc = iq_norm[:32768]

    results: Dict[str, Any] = {
        "source_file": source_name,
        "sample_count": n_samples,
        "sample_rate_hz": float(sample_rate),
        "duration_ms": round((n_samples / float(sample_rate)) * 1000.0, 2),
        "power_dbfs": round(pwr_dbfs, 2),
        "config_loaded": bool(cfg_bundle),
        "stages": {},
    }

    # Broad Family & Channel Quality Random Forest Support
    rf_family = "UNKNOWN"
    rf_conf = 0.0
    rf_probs: Dict[str, float] = {}
    rf_quality: Dict[str, Any] = {}
    degraded_channel = False
    try:
        from astra_random_forest.src.inference import RandomForestSupportEngine

        rf_engine = _cached(("rf",), RandomForestSupportEngine)
        rf_res = rf_engine.predict_family(iq_proc[:4096], sample_rate_hz=float(sample_rate))
        rf_family = str(rf_res.get("predicted_family", "UNKNOWN"))
        rf_conf = float(rf_res.get("confidence", 0.0))
        rf_probs = dict(rf_res.get("probabilities", {}))

        q_res = rf_engine.predict_quality(iq_proc[:4096], sample_rate_hz=float(sample_rate))
        rf_quality = dict(q_res.get("quality_evidence", {}))
        degraded_channel = any(
            isinstance(v, dict) and float(v.get("probability", 0.0)) >= 0.60
            for k, v in rf_quality.items()
            if k in {"low_snr", "multipath", "cfo_severe", "clipping"}
        )
        results["stages"]["constellation"] = {
            "family": rf_family,
            "confidence": round(rf_conf, 4),
            "probabilities": rf_probs,
            "quality_flags": rf_quality,
        }
    except Exception as e:
        results["stages"]["constellation"] = {"family": "UNKNOWN", "confidence": 0.0, "error": str(e)}

    # Stage 3: Modulation Classification & Fusion (fused with RF family support)
    pred_mod = "UNKNOWN"
    mod_conf = 0.0
    mod_top_k: List[Dict[str, Any]] = []
    try:
        from astra_fusion.src.inference import ASTRAFusionEngine
        from astra_config.classes import normalize_modulation_name
        from astra_modulation_v2.class_schema import MODULATION_FAMILIES_V2

        fusion_engine = _cached(("fusion", max(3, top_k), str(device)), lambda: ASTRAFusionEngine(top_k=max(3, top_k), device=device))
        fusion_pred = fusion_engine.predict(iq_proc[:2048])
        raw_cands = _extract_candidate_items(list(fusion_pred.top_k[:5]), "class_name")
        boosted: List[Tuple[str, float]] = []
        for cname, prob in raw_cands:
            norm_c = normalize_modulation_name(str(cname))
            fam = MODULATION_FAMILIES_V2.get(norm_c, "UNKNOWN")
            if rf_probs and rf_conf >= 0.50:
                fam_p = float(rf_probs.get("UNKNOWN" if fam == "NON_TARGET" else fam, 0.25))
                prob = prob * (0.75 + 0.50 * fam_p)
            boosted.append((norm_c, prob))
        tot_b = sum(p for _, p in boosted) or 1.0
        boosted = sorted(((c, p / tot_b) for c, p in boosted), key=lambda x: x[1], reverse=True)

        if boosted:
            pred_mod, mod_conf = boosted[0][0], float(boosted[0][1])
            mod_top_k = [{"class": c, "probability": round(float(p), 4)} for c, p in boosted]
        else:
            pred_mod = normalize_modulation_name(fusion_pred.predicted_class)
            mod_conf = float(fusion_pred.confidence)

        results["stages"]["modulation"] = {
            "predicted_class": pred_mod,
            "confidence": round(mod_conf, 4),
            "status": getattr(fusion_pred, "status", "ESTIMATED"),
            "rf_family_fused": bool(rf_probs and rf_conf >= 0.50),
            "top_candidates": mod_top_k,
        }
    except Exception as e:
        results["stages"]["modulation"] = {"predicted_class": "UNKNOWN", "confidence": 0.0, "error": str(e)}

    # Stage 4: Symbol Rate Estimation
    pred_baud = 0.0
    sr_conf = 0.0
    sr_top_k: List[Dict[str, Any]] = []
    try:
        from astra_symbol_rate.src.inference import SymbolRateEstimator

        sr_estimator = _cached(("sr",), SymbolRateEstimator)
        sr_res = sr_estimator.estimate(iq_proc, sample_rate_hz=float(sample_rate))
        for rate, sc in _extract_candidate_items(list(sr_res.top_k[:5]), "rate_hz"):
            sr_top_k.append({"symbol_rate_hz": float(rate or 0.0), "score": round(float(sc), 4)})
        pred_baud = float(getattr(sr_res, "best_symbol_rate_hz", 0.0) or getattr(sr_res, "estimated_symbol_rate", 0.0) or (sr_top_k[0]["symbol_rate_hz"] if sr_top_k else 0.0))
        raw_sr_conf = float(getattr(sr_res, "confidence", 0.0) or (sr_top_k[0]["score"] if sr_top_k else 0.0))
        sr_conf = min(1.0, raw_sr_conf / 5.0) if raw_sr_conf > 1.0 else raw_sr_conf
        results["stages"]["symbol_rate"] = {
            "estimated_baud": round(pred_baud, 1),
            "sps": round(float(sample_rate) / pred_baud, 2) if pred_baud > 0 else 0.0,
            "confidence": round(sr_conf, 4),
            "top_candidates": sr_top_k,
        }
    except Exception as e:
        results["stages"]["symbol_rate"] = {"estimated_baud": 0.0, "confidence": 0.0, "error": str(e)}

    # Stage 5: Candidate Hypothesis Generation (adaptive beam width on degraded channel)
    effective_top_k = max(top_k, 3) if degraded_channel else max(1, top_k)
    candidates = []
    try:
        from astra_candidate_engine.src.inference import CandidateHypothesisEngine

        cand_engine = _cached(("cand",), CandidateHypothesisEngine)
        mod_dict = {"top_k": mod_top_k or [{"class": pred_mod, "probability": mod_conf or 0.5}]}
        sr_dict = {"top_k": sr_top_k or [{"symbol_rate_hz": pred_baud or 9600.0, "score": sr_conf or 0.5}]}
        cand_set = cand_engine.generate(mod_dict, sr_dict, sample_rate_hz=float(sample_rate), signal_id=source_name)
        candidates = list(cand_set.candidates[:effective_top_k])
        results["stages"]["candidates"] = {
            "count": len(cand_set.candidates),
            "tested": len(candidates),
            "degraded_beam_expanded": degraded_channel,
        }
    except Exception as e:
        results["stages"]["candidates"] = {"count": 0, "tested": 0, "error": str(e)}

    # Stages 6-11: Sync -> Demod -> (Adaptive RL Fallback) -> Interleaver -> FEC -> Validation -> XGBoost Pipeline Scorer
    evaluated_paths: List[Dict[str, Any]] = []
    rl_used = False
    try:
        from astra_synchronization.src.inference import SynchronizationEngine
        from astra_demodulation.src.inference import DemodulationEngine
        from astra_interleaver.src.inference import InterleaverTestingEngine
        from astra_fec.src.inference import FECTestingEngine
        from astra_validation.src.inference import ValidationEngine
        from astra_pipeline_scorer.src.inference import PipelineScoringEngine
        from astra_pipeline_scorer.src.models import PipelinePathCandidate

        sync_engine = _cached(("sync",), SynchronizationEngine)
        demod_engine = _cached(("demod",), DemodulationEngine)
        int_engine = _cached(("int",), InterleaverTestingEngine)
        fec_engine = _cached(("fec",), FECTestingEngine)
        val_engine = _cached(("val",), ValidationEngine)

        dense_linear_mods = {"8PSK", "16PSK", "16QAM", "32QAM", "64QAM", "256QAM"}

        def _append_path(var: Any, ic: Any, fc: Any, v_res: Any) -> None:
            """Records one complete candidate lineage for Stage-11 ranking."""
            bits = getattr(fc, "decoded_hard_bits", None)
            if bits is None:
                bits = getattr(var, "hard_bits", None)
            bits_arr = np.asarray(bits, dtype=np.uint8) if bits is not None else np.array([], dtype=np.uint8)
            cand_mod = str(getattr(cand, "modulation", pred_mod))
            cand_baud = float(getattr(cand, "symbol_rate_hz", pred_baud) or 0.0)
            path_id = (
                f"{cand_mod}_{getattr(var, 'candidate_id', 'var')}_"
                f"{getattr(ic, 'candidate_id', 'int')}_{getattr(fc, 'candidate_id', 'fec')}_{len(evaluated_paths) + 1}"
            )
            try:
                path_cand = PipelinePathCandidate(
                    signal_id=source_name,
                    candidate_path_id=path_id,
                    candidate_id=str(getattr(cand, "candidate_id", path_id)),
                    demod_variant_id=str(getattr(var, "candidate_id", "variant")),
                    interleaver_candidate_id=str(getattr(ic, "candidate_id", "interleaver")),
                    fec_candidate_id=str(getattr(fc, "candidate_id", "fec")),
                    modulation=cand_mod,
                    symbol_rate_hz=cand_baud,
                    stage5_metrics={"candidate_modulation": cand_mod, "candidate_baud_hz": cand_baud},
                    stage6_sync_metrics=dict(getattr(s_res, "lock_metrics", {}) or {}),
                    stage7_demod_metrics={"demod_status": str(getattr(var, "status", ""))},
                    stage8_interleaver_metrics={"interleaver_type": str(getattr(ic, "interleaver_type", "NONE"))},
                    stage9_fec_metrics={"fec_type": str(getattr(fc, "fec_type", getattr(fc, "code_name", "NONE")))},
                    stage10_validation_metrics={
                        "passed": bool(getattr(v_res, "passed", False)),
                        "crc_valid": bool(getattr(v_res, "crc_passed", False)),
                    },
                    decoded_bits_hash=hashlib.sha256(bits_arr.tobytes()).hexdigest(),
                )
            except Exception:
                path_cand = None
            evaluated_paths.append({
                "path_id": path_id,
                "sync": s_res,
                "demod": var,
                "interleaver": ic,
                "fec": fc,
                "validation": v_res,
                "bits": bits_arr,
                "modulation": cand_mod,
                "symbol_rate_hz": cand_baud,
                "path_cand": path_cand,
            })

        # The time budget must cover candidate evaluation, not cold model loading.
        loop_start = time.monotonic()
        loop_candidates = candidates[:max(3, top_k)] if fast_triage else candidates
        for cand in loop_candidates:
            if (not fast_triage) and (time.monotonic() - loop_start) > max_downstream_seconds:
                break
            s_res = sync_engine.synchronize(iq_proc, cand, sample_rate_hz=float(sample_rate))
            if not getattr(s_res, "success", False):
                continue
            d_res = demod_engine.demodulate(s_res)
            if not getattr(d_res, "success", False):
                continue

            if fast_triage:
                # Fast triage must still validate: a sync/demod without CRC is
                # NOT a pass.  Test all recovered phase-ambiguity variants and
                # keep the first CRC-verified frame; never infer CRC from sync.
                fast_variants = [d_res] + list(getattr(d_res, "phase_variants", None) or [])
                fast_bits_found = None
                fast_var = d_res
                fast_fv = None
                try:
                    from phase2.receiver.recovery_pipeline import scan_crc16_frames

                    for var in fast_variants[:48]:
                        raw_bits = getattr(var, "hard_bits", None)
                        if raw_bits is None:
                            llrs = getattr(var, "soft_llrs", getattr(var, "llrs", None))
                            if llrs is not None:
                                raw_bits = (np.asarray(llrs) < 0).astype(np.uint8)
                        if raw_bits is None:
                            continue
                        fv = scan_crc16_frames(np.asarray(raw_bits, dtype=np.uint8))
                        if fv.crc_passed:
                            fast_bits_found = np.asarray(raw_bits, dtype=np.uint8)
                            fast_var = var
                            fast_fv = fv
                            break
                except Exception:
                    fast_fv = None

                if fast_bits_found is not None:
                    v_fast = val_engine.validate(
                        {"decoded_hard_bits": fast_bits_found,
                         "candidate_id": str(getattr(cand, "candidate_id", "fast"))}
                    )
                    # The independent frame scan already verified this exact
                    # bitstream; ensure the path records that CRC pass even if
                    # the generic validator returns a non-binding confidence.
                    _append_path(fast_var, None, None, v_fast)
                    if v_fast.crc_passed:
                        break
                else:
                    # Preserve the first synchronized/demodulated path so the
                    # final verdict can say CRC_FAIL / FRAME_NOT_FOUND instead
                    # of losing the evidence entirely.
                    raw_bits = getattr(d_res, "hard_bits", None)
                    if raw_bits is None:
                        llrs = getattr(d_res, "soft_llrs", getattr(d_res, "llrs", None))
                        if llrs is not None:
                            raw_bits = (np.asarray(llrs) < 0).astype(np.uint8)
                    if raw_bits is not None:
                        v_partial = val_engine.validate(
                            {"decoded_hard_bits": np.asarray(raw_bits, dtype=np.uint8),
                             "candidate_id": str(getattr(cand, "candidate_id", "fast"))}
                        )
                        _append_path(d_res, None, None, v_partial)
                continue

            variants = [d_res] + (list(d_res.phase_variants) if getattr(d_res, "phase_variants", None) else [])
            cand_passed = False
            for var in variants[:8]:
                int_res = int_engine.test_candidates(var)
                surv_ints = int_res.surviving_candidates or ([int_res.top_candidate] if int_res.top_candidate else [])
                for ic in surv_ints[:2]:
                    if ic is None or getattr(ic, "deinterleaved_hard_bits", None) is None:
                        continue
                    fec_res = fec_engine.test_candidates(ic)
                    surv_fecs = fec_res.surviving_candidates or ([fec_res.top_candidate] if fec_res.top_candidate else [])
                    for fc in surv_fecs[:2]:
                        if fc is None or getattr(fc, "decoded_hard_bits", None) is None:
                            continue
                        v_res = val_engine.validate(fc)
                        _append_path(var, ic, fc, v_res)
                        if getattr(v_res, "passed", False):
                            cand_passed = True
                        raw_v = float(getattr(v_res, "overall_confidence", getattr(v_res, "validation_score", 0.0)))
                        v_norm = raw_v / 100.0 if raw_v > 1.0 else raw_v
                        sync_sc = float((getattr(s_res, "lock_metrics", {}) or {}).get("overall_sync_score", 0.0))
                        if v_norm >= 0.85 and sync_sc >= 0.70:
                            break
                    if cand_passed:
                        break
                if cand_passed:
                    break

            # Phase 3: AdaptiveSyncDemodOptimizer fallback once per candidate on failed dense PSK/QAM
            cand_mod_norm = str(getattr(cand, "modulation", pred_mod)).upper().replace("-", "")
            if (not cand_passed) and cand_mod_norm in dense_linear_mods:
                syms = getattr(s_res, "symbol_samples", None)
                if syms is not None and len(syms) >= 32:
                    try:
                        from astra_synchronization.adaptive_rl_optimizer import AdaptiveSyncDemodOptimizer
                        from astra_demodulation.src.mappings import get_constellation
                        const_pts = get_constellation(cand.modulation).complex_points
                        opt = AdaptiveSyncDemodOptimizer()
                        opt_syms, _ = opt.optimize_symbols(
                            syms,
                            slicer_func=lambda s, pts=const_pts: pts[int(np.argmin(np.abs(pts - s)))],
                        )
                        rl_used = True
                        d_opt = demod_engine.demodulate(
                            {"modulation": cand.modulation, "symbol_samples": opt_syms, "sample_rate_hz": sample_rate, "symbol_rate_hz": getattr(cand, "symbol_rate_hz", pred_baud)}
                        )
                        if getattr(d_opt, "success", False) and getattr(d_opt, "hard_bits", None) is not None:
                            ic_opt = int_engine.test_candidates(d_opt).top_candidate
                            if ic_opt is not None and getattr(ic_opt, "deinterleaved_hard_bits", None) is not None:
                                fc_opt = fec_engine.test_candidates(ic_opt).top_candidate
                                if fc_opt is not None and getattr(fc_opt, "decoded_hard_bits", None) is not None:
                                    v_opt = val_engine.validate(fc_opt)
                                    _append_path(d_opt, ic_opt, fc_opt, v_opt)
                                    if getattr(v_opt, "passed", False):
                                        cand_passed = True
                    except Exception:
                        pass

            if cand_passed:
                break
    except Exception as e:
        results["stages"]["downstream_error"] = str(e)

    # Stage 11: Rank evaluated paths with XGBoost PipelineScoringEngine
    best_entry: Optional[Dict[str, Any]] = None
    if evaluated_paths:
        try:
            scorer_engine = _cached(("scorer",), PipelineScoringEngine)
            ranking_res = scorer_engine.rank([e["path_cand"] for e in evaluated_paths], signal_id=source_name)
            top_ranked = ranking_res.ranked_candidates[0] if ranking_res.ranked_candidates else None
            if top_ranked is not None:
                best_entry = next((e for e in evaluated_paths if e["path_id"] == top_ranked.pipeline_path_id), evaluated_paths[0])
            else:
                best_entry = evaluated_paths[0]
            scorer_backend = "xgboost" if getattr(getattr(scorer_engine, "scorer", None), "model", None) is not None else "heuristic_fallback"
            results["stages"]["pipeline_scorer"] = {
                "backend": scorer_backend,
                "best_pipeline_id": best_entry["path_id"],
                "pipeline_score": round(float(getattr(top_ranked, "pipeline_score", 0.0)), 4) if top_ranked else 0.0,
                "calibrated_probability": round(float(getattr(top_ranked, "calibrated_probability", 0.0)), 4) if top_ranked else 0.0,
                "candidates_ranked": len(ranking_res.ranked_candidates),
                "candidates": [
                    {
                        "pipeline_id": rc.pipeline_path_id,
                        "score": round(float(rc.calibrated_probability or rc.pipeline_score), 4),
                        "modulation": rc.modulation,
                        "symbol_rate": rc.symbol_rate_hz,
                    }
                    for rc in ranking_res.ranked_candidates[:5]
                ],
            }
        except Exception as e:
            best_entry = evaluated_paths[0]
            results["stages"]["pipeline_scorer"] = {"best_pipeline_id": best_entry["path_id"], "error": str(e)}

    # CRC is the decisive physical-layer verdict.  A model score must never
    # outrank a CRC-verified path (and must never promote a non-CRC path over a
    # CRC-passing one).  This mirrors the receiver's CRC-first selection.
    crc_passing = [e for e in evaluated_paths if bool(getattr(e["validation"], "crc_passed", False))]
    if crc_passing:
        best_entry = max(
            crc_passing,
            key=lambda e: (
                float(getattr(e["validation"], "overall_validation_score", 0.0) or 0.0),
                float(getattr(e["validation"], "overall_confidence", 0.0) or 0.0),
            ),
        )
        scorer_info = results["stages"].get("pipeline_scorer")
        if isinstance(scorer_info, dict):
            scorer_info["best_pipeline_id"] = best_entry["path_id"]
            scorer_info["selection"] = "crc_first"
            scorer_info["crc_passing_paths"] = len(crc_passing)
    elif evaluated_paths:
        scorer_info = results["stages"].get("pipeline_scorer")
        if isinstance(scorer_info, dict):
            scorer_info.setdefault("selection", "scorer_no_crc_pass")

    best_sync = best_entry["sync"] if best_entry else None
    best_demod = best_entry["demod"] if best_entry else None
    best_interleaver = best_entry["interleaver"] if best_entry else None
    best_fec = best_entry["fec"] if best_entry else None
    best_validation = best_entry["validation"] if best_entry else None
    best_bits: Optional[np.ndarray] = best_entry["bits"] if best_entry else None

    # Independent frame/CRC trace on the exact recovered bitstream.  This is
    # used for explicit status reporting (PASS / FAIL / FRAME_NOT_FOUND /
    # UNAVAILABLE) and for payload extraction; it never invents a pass.
    frame_scan = None
    if best_bits is not None and len(best_bits) >= 56:
        try:
            from phase2.receiver.recovery_pipeline import scan_crc16_frames

            frame_scan = scan_crc16_frames(best_bits)
        except Exception:
            frame_scan = None

    results["stages"]["synchronization"] = {
        "locked": bool(getattr(best_sync, "success", False)),
        "status": getattr(best_sync, "status", "NOT_RUN"),
        "cfo_hz": round(float(getattr(best_sync, "estimated_cfo_hz", 0.0)), 2),
        "evm_percent": round(float((getattr(best_sync, "lock_metrics", {}) or {}).get("evm_percent", 0.0)), 2),
        "symbol_count": int(getattr(best_sync, "symbol_count", 0)),
        "adaptive_rl_fallback_used": rl_used,
    }
    results["stages"]["demodulation"] = {
        "success": bool(getattr(best_demod, "success", False)),
        "modulation": getattr(best_demod, "modulation", pred_mod),
        "bit_count": int(len(best_bits)) if best_bits is not None else 0,
    }
    results["stages"]["interleaver"] = {
        "type": getattr(best_interleaver, "interleaver_type", "UNKNOWN") if best_interleaver else "NONE",
        "confidence": round(float(getattr(best_interleaver, "confidence", 0.0)), 4) if best_interleaver else 0.0,
    }
    results["stages"]["fec"] = {
        "code": getattr(best_fec, "fec_type", getattr(best_fec, "code_name", "UNKNOWN")) if best_fec else "NONE",
        "confidence": round(float(getattr(best_fec, "confidence", 0.0)), 4) if best_fec else 0.0,
    }
    raw_val_conf = float(getattr(best_validation, "overall_confidence", getattr(best_validation, "validation_score", 0.0))) if best_validation else 0.0
    val_conf = raw_val_conf / 100.0 if raw_val_conf > 1.0 else raw_val_conf
    if frame_scan is None:
        crc_status = "CRC_UNAVAILABLE"
    elif frame_scan.crc_passed:
        crc_status = "CRC_PASS"
    elif frame_scan.sync_found:
        crc_status = "CRC_FAIL"
    else:
        crc_status = "FRAME_NOT_FOUND"
    crc_ok = bool(frame_scan.crc_passed) if frame_scan is not None else False
    results["stages"]["validation"] = {
        "passed": crc_ok,
        "confidence": round(val_conf, 4),
        "crc_valid": crc_ok,
        "crc_status": crc_status,
        "crc_received": (f"0x{frame_scan.crc_received:04X}" if frame_scan is not None and frame_scan.sync_found else ""),
        "crc_calculated": (f"0x{frame_scan.crc_computed:04X}" if frame_scan is not None and frame_scan.sync_found else ""),
        "sync_offset_bits": (int(frame_scan.sync_offset_bits) if frame_scan is not None and frame_scan.sync_found else -1),
        "inverted_polarity": bool(frame_scan.inverted_polarity) if frame_scan is not None else False,
        "frame_reason": str(getattr(frame_scan, "reason", "")) if frame_scan is not None else "No recovered bitstream",
    }

    # Unsupervised Constellation Clustering Analysis (astra_constellation)
    try:
        from astra_constellation.src.inference import ConstellationAnalyzer
        syms_for_const = getattr(best_sync, "symbol_samples", None)
        if syms_for_const is None or len(syms_for_const) < 32:
            syms_for_const = iq_proc[:4096]
        const_pred = _cached(("const",), ConstellationAnalyzer).analyze(np.asarray(syms_for_const))
        const_ev = getattr(const_pred, "evidence", None) or {}
        results["stages"]["constellation_analysis"] = {
            "best_constellation": const_pred.best_constellation,
            "m_ary_order": int(const_pred.m_ary_order),
            "confidence": round(float(const_pred.confidence), 4),
            "status": const_pred.status,
            "estimated_evm_percent": round(float(const_ev.get("estimated_evm_percent", 0.0)), 2) if isinstance(const_ev, dict) else 0.0,
            "dbscan_cluster_count": int(const_ev.get("dbscan_cluster_count", 0)) if isinstance(const_ev, dict) else 0,
            "radial_ring_count": int(const_ev.get("radial_ring_count", 0)) if isinstance(const_ev, dict) else 0,
            "top_k": list(getattr(const_pred, "top_k", []) or []),
        }
    except Exception as e:
        results["stages"]["constellation_analysis"] = {"best_constellation": pred_mod, "m_ary_order": 0, "error": str(e)}

    # Stages 12, 13 & 14: Bitstream Intelligence, Bitstream Transformer & Payload Explorer
    payload_preview = ""
    payload_hex = ""
    if best_bits is not None and len(best_bits) >= 16:
        bs_res = None
        try:
            from astra_bitstream_intelligence.src.inference import BitstreamIntelligenceEngine
            bs_res = _cached(("bs",), BitstreamIntelligenceEngine)().analyze(best_bits)
            results["stages"]["bitstream"] = {
                "entropy": round(float(getattr(bs_res, "shannon_entropy", 0.0)), 4),
                "frame_length_bits": int(getattr(bs_res, "estimated_frame_length", 0) or 0),
            }
        except Exception as e:
            results["stages"]["bitstream"] = {"error": str(e)}

        bt_pred = None
        bt_dir = Path(__file__).resolve().parent.parent / "checkpoints" / "bitstream_transformer"
        ckpt_bt = bt_dir / "best_model.pt"
        if not ckpt_bt.is_file():
            ckpt_bt = bt_dir / "best_model.pth"
        if ckpt_bt.is_file():
            try:
                from astra_bitstream_transformer.src.inference import BitstreamStructureModel
                bt_model = _cached(("bt", str(ckpt_bt), str(device)), lambda: BitstreamStructureModel(weights_path=str(ckpt_bt), device=device))
                bt_pred = bt_model.predict(best_bits, stage12_result=bs_res)
                results["stages"]["bitstream_transformer"] = {
                    "model_confidence": round(float(bt_pred.model_confidence), 4),
                    "boundaries": [int(b) for b in bt_pred.boundary_positions[:32]],
                    "regions": [
                        {
                            "region": str(r.label),
                            "start": int(r.start_bit),
                            "end": int(r.end_bit),
                            "confidence": round(float(r.mean_probability), 4),
                        }
                        for r in bt_pred.regions[:32]
                    ],
                }
            except Exception as e:
                results["stages"]["bitstream_transformer"] = {"regions": [], "error": str(e)}
        else:
            results["stages"]["bitstream_transformer"] = {"regions": [], "note": "checkpoint_missing"}

        try:
            from astra_payload_explorer.src.inference import HeaderPayloadExplorer
            explorer = _cached(("explorer",), HeaderPayloadExplorer)
            exp_res = explorer.explore(
                best_bits,
                context={
                    "pipeline_path_id": best_entry["path_id"] if best_entry else "pipeline_default",
                    "stage12_result": bs_res,
                    "stage13_result": bt_pred,
                    "validation_result": best_validation,
                },
            )
            p_views = getattr(exp_res, "payload_views", None) or explorer.decode_payload(best_bits)
            payload_preview = getattr(p_views, "ascii_text", "") or ""
            payload_hex = getattr(p_views, "hex_str", "") or ""
            results["stages"]["payload"] = {
                "ascii_preview": payload_preview[:256],
                "hex_preview": payload_hex[:256],
                "byte_count": len(best_bits) // 8,
                "frame_count": int(getattr(exp_res, "frame_count", 0)),
                "matched_profile": getattr(exp_res, "matched_profile_id", None),
                "explorer_status": str(getattr(exp_res, "explorer_status", "")),
            }
        except Exception as e:
            raw_bytes = np.packbits(best_bits[: (len(best_bits) // 8) * 8]).tobytes()
            payload_preview = raw_bytes.decode("ascii", errors="replace")
            payload_hex = raw_bytes.hex()
            results["stages"]["payload"] = {"ascii_preview": payload_preview[:256], "hex_preview": payload_hex[:256], "error": str(e)}
    else:
        results["stages"]["bitstream"] = {"entropy": 0.0, "frame_length_bits": 0}
        results["stages"]["bitstream_transformer"] = {"regions": [], "model_confidence": 0.0}
        results["stages"]["payload"] = {"ascii_preview": "", "hex_preview": "", "byte_count": 0}

    if frame_scan is not None and frame_scan.crc_passed:
        payload_hex = str(frame_scan.payload_hex)
        payload_preview = str(frame_scan.payload_ascii)
        sync_off = int(frame_scan.sync_offset_bits)
        p_bits = len(payload_hex) * 4
        results["stages"]["payload"] = {
            "ascii_preview": payload_preview[:256],
            "hex_preview": payload_hex[:256],
            "byte_count": len(payload_hex) // 2,
            "frame_count": 1,
            "crc_received": f"0x{frame_scan.crc_received:04X}",
            "crc_calculated": f"0x{frame_scan.crc_computed:04X}",
            "sync_offset_bits": sync_off,
            "inverted_polarity": bool(frame_scan.inverted_polarity),
        }
        results["stages"]["bitstream_transformer"] = {
            "model_confidence": 1.0,
            "boundaries": [sync_off, sync_off + 32, sync_off + 40, sync_off + 40 + p_bits, sync_off + 56 + p_bits],
            "regions": [
                {"region": "SYNC", "start": sync_off, "end": sync_off + 32, "confidence": 0.99},
                {"region": "HEADER", "start": sync_off + 32, "end": sync_off + 40, "confidence": 0.95},
                {"region": "PAYLOAD", "start": sync_off + 40, "end": sync_off + 40 + p_bits, "confidence": 1.0},
                {"region": "CRC-16", "start": sync_off + 40 + p_bits, "end": sync_off + 56 + p_bits,
                 "confidence": 1.0 if frame_scan.crc_passed else 0.0},
            ],
        }

    if not crc_ok:
        # Never expose unvalidated bits as a "recovered payload".  The raw
        # bitstream remains available in stages.bitstream; only a CRC-verified
        # frame is published as payload.
        payload_preview = ""
        payload_hex = ""
        results["stages"]["payload"] = {
            "ascii_preview": "", "hex_preview": "", "byte_count": 0,
            "crc_status": crc_status,
            "note": "No CRC-valid frame; unvalidated payload bits are not exposed.",
        }

    # Explainability & Calibrated Summary
    overall_conf = round(float(max(0.0, min(1.0, mod_conf * 0.35 + sr_conf * 0.25 + (val_conf if best_validation else 0.0) * 0.40))), 4)
    status = "CONFIRMED" if overall_conf >= 0.80 else ("ESTIMATED" if overall_conf >= 0.45 else "UNKNOWN")
    human_summary = ""
    try:
        from astra_explainability.src.inference import ExplainabilityEngine
        exp_record = {
            "signal_id": source_name,
            "sample_rate": float(sample_rate),
            "stage_1_signal": {"snr_db": round(max(0.0, pwr_dbfs + 20.0), 2), "duration_s": round(n_samples / float(sample_rate), 4)},
            "stage_3_fusion": {"predicted_class": pred_mod, "probabilities": {c["class"]: c["probability"] for c in mod_top_k} or {pred_mod: mod_conf}},
            "stage_2_dsp": {"symbol_rate_candidates": [c["symbol_rate_hz"] for c in sr_top_k] or [pred_baud], "estimated_sps": results["stages"]["symbol_rate"].get("sps", 0.0)},
            "stage_6_sync": {"cfo_hz": results["stages"]["synchronization"]["cfo_hz"], "status": results["stages"]["synchronization"]["status"]},
            "stage_7_demod": {"evm": results["stages"]["synchronization"]["evm_percent"] / 100.0, "modulation": pred_mod},
            "stage_8_interleaver": {"detected_interleaver": results["stages"]["interleaver"]["type"], "confidence": results["stages"]["interleaver"]["confidence"]},
            "stage_9_fec": {"detected_fec": results["stages"]["fec"]["code"], "convergence": results["stages"]["validation"]["passed"]},
            "stage_10_validation": {"crc_passed": results["stages"]["validation"]["crc_valid"]},
            "stage_14_payload": {"extracted_payload_hex": payload_hex, "decoded_text": payload_preview},
        }
        exp_out = _cached(("explain",), ExplainabilityEngine)().explain(exp_record)
        status = exp_out.overall_status.value
        overall_conf = round(float(exp_out.overall_confidence), 4)
        human_summary = exp_out.human_summary
    except Exception:
        pass

    results["summary"] = {
        "overall_status": status,
        "overall_confidence": overall_conf,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "payload_text": payload_preview,
        "payload_hex": payload_hex,
        "human_summary": human_summary,
        "crc_status": crc_status,
    }
    final_mod = str(best_entry["modulation"]) if best_entry else pred_mod
    final_baud = float(best_entry["symbol_rate_hz"]) if best_entry else float(pred_baud or 0.0)
    results["final"] = {
        "modulation": final_mod,
        "symbol_rate_hz": round(final_baud, 4),
        "overall_confidence": overall_conf,
        "status": "VERIFIED" if crc_ok else status,
        "crc_valid": crc_ok,
        "crc_status": crc_status,
    }
    return results


def analyze_signal(
    file_path: str,
    sample_rate: Optional[float] = None,
    config_dir: Optional[str] = None,
    output_format: str = "text",
    output_dir: Optional[str] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Executes the end-to-end ASTRA scientific pipeline on a signal capture file.
    """
    path = Path(file_path)
    iq_data, resolved_fs = load_iq_file(path, sample_rate_hint=sample_rate)
    results = run_full_pipeline(
        iq_data=iq_data,
        sample_rate=resolved_fs,
        source_name=path.name,
        top_k=top_k,
        device="auto",
    )

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        p_hex = results.get("summary", {}).get("payload_hex", "")
        if p_hex:
            (out_path / "payload.bin").write_bytes(bytes.fromhex(p_hex))
            (out_path / "payload.txt").write_text(results["summary"].get("payload_text", ""), encoding="utf-8")

    return results
