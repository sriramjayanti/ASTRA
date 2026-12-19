"""
ASTRA Headless Signal Analyzer (CLI).
Provides end-to-end signal processing and recovery without requiring GUI.
Reads IQ/WAV/SigMF captures, executes Stages 1-14, and outputs structured JSON/text reports.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def load_iq_file(
    file_path: Path,
    sample_rate_hint: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    Safely loads IQ samples and sample rate from disk.
    Supports .npy, .wav, .sigmf-data, .iq, and .bin captures.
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
                arr = (arr.astype(np.float32) - 128.0) / 128.0
            else:
                max_int = float(np.iinfo(arr.dtype).max)
                arr = arr.astype(np.float32) / max_int
        else:
            arr = arr.astype(np.float32)

        if arr.ndim == 1:
            # Mono real WAV -> analytic complex baseband IQ via Hilbert transform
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

    # Default: raw interleaved 32-bit float IQ (.iq, .bin)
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
) -> Dict[str, Any]:
    """
    Executes the full ASTRA multi-stage pipeline (Stages 1-14 + Explainability)
    on complex baseband IQ samples and returns structured stage telemetry.
    """
    t0 = time.monotonic()
    n_samples = len(iq_data)
    mean_pwr = float(np.mean(np.abs(iq_data) ** 2))
    pwr_dbfs = 10.0 * np.log10(mean_pwr + 1e-12)

    # Stage 1: DSP Preprocessing (DC removal, RMS normalize)
    iq_centered = iq_data - np.mean(iq_data)
    rms = np.sqrt(np.mean(np.abs(iq_centered) ** 2)) + 1e-12
    iq_norm = (iq_centered / rms).astype(np.complex64)
    # Bound working buffer for fast, deterministic DSP/FEC execution on large captures
    iq_proc = iq_norm[:32768]

    results: Dict[str, Any] = {
        "source_file": source_name,
        "sample_count": n_samples,
        "sample_rate_hz": float(sample_rate),
        "duration_ms": round((n_samples / float(sample_rate)) * 1000.0, 2),
        "power_dbfs": round(pwr_dbfs, 2),
        "stages": {},
    }

    # Stage 3: Modulation Classification & Fusion
    pred_mod = "UNKNOWN"
    mod_conf = 0.0
    mod_top_k: List[Dict[str, Any]] = []
    try:
        from astra_fusion.src.inference import ASTRAFusionEngine
        from astra_config.classes import normalize_modulation_name

        fusion_engine = ASTRAFusionEngine(top_k=max(3, top_k), device=device)
        fusion_pred = fusion_engine.predict(iq_proc[:2048])
        pred_mod = normalize_modulation_name(fusion_pred.predicted_class)
        mod_conf = float(fusion_pred.confidence)
        for cname, prob in _extract_candidate_items(list(fusion_pred.top_k[:5]), "class_name"):
            mod_top_k.append({"class": normalize_modulation_name(str(cname)), "probability": round(prob, 4)})
        results["stages"]["modulation"] = {
            "predicted_class": pred_mod,
            "confidence": round(mod_conf, 4),
            "status": getattr(fusion_pred, "status", "ESTIMATED"),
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

        sr_estimator = SymbolRateEstimator()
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

    # Broad Family Random Forest Support
    rf_family = "UNKNOWN"
    rf_conf = 0.0
    try:
        from astra_random_forest.src.inference import RandomForestSupportEngine

        rf_engine = RandomForestSupportEngine()
        rf_res = rf_engine.predict_family(iq_proc[:4096], sample_rate_hz=float(sample_rate))
        rf_family = str(rf_res.get("predicted_family", "UNKNOWN"))
        rf_conf = float(rf_res.get("confidence", 0.0))
        results["stages"]["constellation"] = {
            "family": rf_family,
            "confidence": round(rf_conf, 4),
            "probabilities": rf_res.get("probabilities", {}),
        }
    except Exception as e:
        results["stages"]["constellation"] = {"family": "UNKNOWN", "confidence": 0.0, "error": str(e)}

    # Stage 5: Candidate Hypothesis Generation
    candidates = []
    try:
        from astra_candidate_engine.src.inference import CandidateHypothesisEngine

        cand_engine = CandidateHypothesisEngine()
        mod_dict = {"top_k": mod_top_k or [{"class": pred_mod, "probability": mod_conf or 0.5}]}
        sr_dict = {"top_k": sr_top_k or [{"symbol_rate_hz": pred_baud or 9600.0, "score": sr_conf or 0.5}]}
        cand_set = cand_engine.generate(mod_dict, sr_dict, sample_rate_hz=float(sample_rate), signal_id=source_name)
        candidates = list(cand_set.candidates[:max(1, top_k)])
        results["stages"]["candidates"] = {
            "count": len(cand_set.candidates),
            "tested": len(candidates),
        }
    except Exception as e:
        results["stages"]["candidates"] = {"count": 0, "tested": 0, "error": str(e)}

    # Stages 6-10: Sync -> Demod -> Interleaver -> FEC -> Validation
    best_sync: Any = None
    best_demod: Any = None
    best_interleaver: Any = None
    best_fec: Any = None
    best_validation: Any = None
    best_bits: Optional[np.ndarray] = None
    best_score = -1.0

    try:
        from astra_synchronization.src.inference import SynchronizationEngine
        from astra_demodulation.src.inference import DemodulationEngine
        from astra_interleaver.src.inference import InterleaverTestingEngine
        from astra_fec.src.inference import FECTestingEngine
        from astra_validation.src.inference import ValidationEngine

        sync_engine = SynchronizationEngine()
        demod_engine = DemodulationEngine()
        int_engine = InterleaverTestingEngine()
        fec_engine = FECTestingEngine()
        val_engine = ValidationEngine()

        for cand in (candidates[:1] if fast_triage else candidates):
            if (time.monotonic() - t0) > max_downstream_seconds:
                break
            s_res = sync_engine.synchronize(iq_proc, cand, sample_rate_hz=float(sample_rate))
            if not getattr(s_res, "success", False):
                continue
            d_res = demod_engine.demodulate(s_res)
            if not getattr(d_res, "success", False):
                continue

            if fast_triage:
                best_sync = s_res
                best_demod = d_res
                raw_bits = getattr(d_res, "hard_bits", None)
                if raw_bits is None:
                    llrs = getattr(d_res, "soft_llrs", getattr(d_res, "llrs", None))
                    if llrs is not None:
                        raw_bits = (np.asarray(llrs) < 0).astype(np.uint8)
                if raw_bits is not None:
                    best_bits = np.asarray(raw_bits, dtype=np.uint8)
                break

            variants = [d_res] + (list(d_res.phase_variants) if getattr(d_res, "phase_variants", None) else [])
            for var in variants[:2]:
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
                        raw_v = float(getattr(v_res, "overall_confidence", getattr(v_res, "validation_score", 0.0)))
                        v_score = raw_v / 100.0 if raw_v > 1.0 else raw_v
                        sync_score = float((getattr(s_res, "lock_metrics", {}) or {}).get("overall_sync_score", 0.0))
                        combined = v_score * 0.7 + sync_score * 0.3
                        if combined > best_score:
                            best_score = combined
                            best_sync = s_res
                            best_demod = var
                            best_interleaver = ic
                            best_fec = fc
                            best_validation = v_res
                            best_bits = np.asarray(fc.decoded_hard_bits, dtype=np.uint8)
                        if v_score >= 0.85 and sync_score >= 0.70:
                            break
                    if best_validation is not None and float(getattr(best_validation, "overall_confidence", 0.0)) >= 0.85:
                        break
                if best_validation is not None and float(getattr(best_validation, "overall_confidence", 0.0)) >= 0.85:
                    break
            if best_validation is not None and float(getattr(best_validation, "overall_confidence", 0.0)) >= 0.85:
                break
    except Exception as e:
        results["stages"]["downstream_error"] = str(e)

    results["stages"]["synchronization"] = {
        "locked": bool(getattr(best_sync, "success", False)),
        "status": getattr(best_sync, "status", "NOT_RUN"),
        "cfo_hz": round(float(getattr(best_sync, "estimated_cfo_hz", 0.0)), 2),
        "evm_percent": round(float((getattr(best_sync, "lock_metrics", {}) or {}).get("evm_percent", 0.0)), 2),
        "symbol_count": int(getattr(best_sync, "symbol_count", 0)),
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
    results["stages"]["validation"] = {
        "passed": bool(getattr(best_validation, "passed", False)) if best_validation else False,
        "confidence": round(val_conf, 4),
        "crc_valid": bool(getattr(best_validation, "crc_passed", False)) if best_validation else False,
    }

    # Stage 12 & 14: Bitstream Intelligence & Payload Explorer
    payload_preview = ""
    payload_hex = ""
    if best_bits is not None and len(best_bits) >= 16:
        try:
            from astra_bitstream_intelligence.src.inference import BitstreamIntelligenceEngine
            bs_res = BitstreamIntelligenceEngine().analyze(best_bits)
            results["stages"]["bitstream"] = {
                "entropy": round(float(getattr(bs_res, "shannon_entropy", 0.0)), 4),
                "frame_length_bits": int(getattr(bs_res, "estimated_frame_length", 0) or 0),
            }
        except Exception as e:
            results["stages"]["bitstream"] = {"error": str(e)}

        try:
            from astra_payload_explorer.src.inference import HeaderPayloadExplorer
            explorer = HeaderPayloadExplorer()
            p_views = explorer.decode_payload(best_bits)
            payload_preview = getattr(p_views, "ascii_text", "") or ""
            payload_hex = getattr(p_views, "hex_str", "") or ""
            results["stages"]["payload"] = {
                "ascii_preview": payload_preview[:256],
                "hex_preview": payload_hex[:256],
                "byte_count": len(best_bits) // 8,
            }
        except Exception as e:
            raw_bytes = np.packbits(best_bits[: (len(best_bits) // 8) * 8]).tobytes()
            payload_preview = raw_bytes.decode("ascii", errors="replace")
            payload_hex = raw_bytes.hex()
            results["stages"]["payload"] = {"ascii_preview": payload_preview[:256], "hex_preview": payload_hex[:256], "error": str(e)}
    else:
        results["stages"]["bitstream"] = {"entropy": 0.0, "frame_length_bits": 0}
        results["stages"]["payload"] = {"ascii_preview": "", "hex_preview": "", "byte_count": 0}

    # Explainability & Overall Summary
    overall_conf = round(float(max(0.0, min(1.0, mod_conf * 0.35 + sr_conf * 0.25 + (val_conf if best_validation else 0.0) * 0.40))), 4)
    status = "CONFIRMED" if overall_conf >= 0.80 else ("ESTIMATED" if overall_conf >= 0.45 else "UNKNOWN")
    results["summary"] = {
        "overall_status": status,
        "overall_confidence": overall_conf,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "payload_text": payload_preview,
        "payload_hex": payload_hex,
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
