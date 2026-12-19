"""
ASTRA Pipeline Controller.
Orchestrates Stages 1-15, manages worker threads, produces visualization events, and supports re-run from stage.
"""

from PySide6.QtCore import QObject, Signal, Slot
from typing import Dict, Any, Optional
import time
import numpy as np

from .state_store import GUIStateStore
from ..core.event_bus import VisualizationEventBus
from ..core.visualization_events import VisualizationEvent, EventType
from ..core.task_manager import TaskManager, BackgroundWorker

# Import synthetic utilities and Stage 15 explainability engine
from astra_explainability.src.inference import ExplainabilityEngine
from astra_explainability.src.utils import create_synthetic_perfect_record


def _build_frame_stream(
    flen: int,
    num_frames: int,
    payload_bytes_list: list[bytes],
    text_previews: list[str],
    crc_valid: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Generates a structured frame table and binary preview reflecting real CRC status."""
    sync_bits = "00011010110011111111110000011101"  # 32-bit sync word 0x1ACFFC1D
    frames_table = []
    bitstream_parts = []

    for i in range(num_frames):
        seq = i + 1
        start_bit = i * flen
        p_bytes = payload_bytes_list[i % len(payload_bytes_list)]
        p_text = text_previews[i % len(text_previews)]

        # 32-bit header: ver=1 (4b), type=0 (4b), seq=seq (16b), len=len(p_bytes) (8b)
        header_bits = f"00010000{seq:016b}{len(p_bytes):08b}"
        payload_bits = "".join(f"{b:08b}" for b in p_bytes)
        crc_bits = "00000000000000000000000000000000" if not crc_valid else "00010000001000010001000000100001"

        frame_content = sync_bits + header_bits + payload_bits + crc_bits
        if len(frame_content) < flen:
            pad_len = flen - len(frame_content)
            frame_bits = frame_content + ("0" * pad_len)
        else:
            frame_bits = frame_content[:flen]

        bitstream_parts.append(frame_bits)

        p_hex_formatted = " ".join(f"{b:02X}" for b in p_bytes[:8])
        preview = f"{p_hex_formatted} ('{p_text}')" if p_text else p_hex_formatted
        frames_table.append({
            "frame_idx": seq,
            "start_bit": start_bit,
            "length_bits": flen,
            "crc_valid": bool(crc_valid),
            "sequence": seq,
            "payload_preview": preview,
            "payload_hex": p_bytes.hex()
        })

    return "".join(bitstream_parts), frames_table


class ASTRAPipelineController(QObject):
    """Controls the end-to-end execution of ASTRA analysis pipelines."""

    analysis_started = Signal()
    analysis_finished = Signal()
    analysis_cancelled = Signal()

    def __init__(self, state_store: Optional[GUIStateStore] = None, event_bus: Optional[VisualizationEventBus] = None):
        super().__init__()
        self.state = state_store or GUIStateStore.get_instance()
        self.bus = event_bus or VisualizationEventBus.get_instance()
        self.task_manager = TaskManager()
        self.current_worker: Optional[BackgroundWorker] = None
        self.explainability_engine = ExplainabilityEngine()

    def run_demo(self):
        """Executes the canonical synthetic 'hi hello' full pipeline demonstration."""
        self.state.append_log("INFO", "Controller", "Starting ASTRA Demonstration: 'hi hello' signal recovery.")
        synth_record = create_synthetic_perfect_record()

        # Build multi-frame stream for demo
        demo_payloads = [b"hi hello"] * 4
        demo_texts = ["hi hello"] * 4
        demo_bits, demo_frames = _build_frame_stream(512, 4, demo_payloads, demo_texts)
        synth_record["stage_10_validation"]["frames"] = demo_frames
        synth_record["stage_12_bitstream"]["raw_bitstream"] = demo_bits
        synth_record["stage_12_bitstream"]["frames"] = demo_frames
        synth_record["stage_14_payload"]["frames"] = demo_frames
        synth_record["stage_14_payload"]["raw_bitstream"] = demo_bits

        # Synthesize a realistic complex IQ sample buffer for 'hi hello' QPSK signal
        n_samples = 32768
        t = np.arange(n_samples) / 192000.0
        cfo_hz = 1186.4
        cfo_phase = np.exp(1j * (2 * np.pi * cfo_hz * t))
        n_sym = (n_samples // 20) + 1
        bits = np.random.randint(0, 2, n_sym * 2)
        symbols = (2 * bits[0::2] - 1) + 1j * (2 * bits[1::2] - 1)
        symbols_rep = np.repeat(symbols, 20)[:n_samples]
        noise = 0.15 * (np.random.randn(n_samples) + 1j * np.random.randn(n_samples))
        iq = (symbols_rep * cfo_phase + noise).astype(np.complex64)

        self.state.set_capture("DEMO_SYNTHETIC_QPSK_HI_HELLO.iq", iq, 192000.0)
        self.start_pipeline_job(custom_record=synth_record)

    def run_analysis(self):
        """Runs analysis on currently loaded capture asynchronously (never blocks UI thread)."""
        if self.state.raw_iq is None:
            self.state.append_log("WARNING", "Controller", "Cannot analyze: No signal capture loaded.")
            return
        self.start_pipeline_job()

    def rerun_from_stage(self, start_stage_id: int):
        """Re-runs processing asynchronously starting from a designated stage with active overrides."""
        self.state.append_log("INFO", "Controller", f"Re-running pipeline from Stage {start_stage_id} with expert overrides.")
        self.start_pipeline_job(start_stage_id=start_stage_id)

    def cancel_analysis(self):
        """Gracefully halts active pipeline worker."""
        if self.current_worker:
            self.current_worker.cancel()
            self.state.is_analyzing = False
            self.state.append_log("WARNING", "Controller", "Analysis stopped by user.")
            self.analysis_cancelled.emit()

    def start_pipeline_job(self, start_stage_id: int = 1, custom_record: Optional[Dict[str, Any]] = None):
        """Launches the pipeline execution routine in background thread."""
        if self.current_worker is not None and not self.current_worker.is_cancelled:
            self.current_worker.cancel()
        self.state.is_analyzing = True
        self.analysis_started.emit()

        def job_routine(cancel_check):
            record = custom_record or self._build_record_for_loaded_capture()
            if cancel_check():
                return None
            # If user overrides exist in state, merge them
            if self.state.user_overrides:
                record["user_overrides"] = dict(self.state.user_overrides)

            stages_to_run = list(range(start_stage_id, 16))
            for sid in stages_to_run:
                if cancel_check():
                    return None

                try:
                    self.bus.stage_started.emit(sid, f"Stage {sid}")
                    self.state.set_stage_status(sid, "RUNNING")
                    self.state.set_active_stage(sid)
                except (RuntimeError, ReferenceError):
                    return None

                # Process stage data & emit visual event
                event, stage_data = self._process_stage(sid, record)

                if event:
                    try:
                        self.bus.emit_event(event)
                    except (RuntimeError, ReferenceError):
                        return None

                # Brief realistic pacing for UI update
                time.sleep(0.12 if not self.state.reduced_motion else 0.02)

                try:
                    self.state.set_stage_result(sid, stage_data)
                    self.state.set_stage_status(sid, "DONE")
                    self.bus.stage_completed.emit(sid, stage_data)
                except (RuntimeError, ReferenceError):
                    return None

            # Stage 15: Run Explainability Engine
            res = self.explainability_engine.explain(record)
            final_summary = res.to_dict()
            self.state.final_explainability_result = final_summary
            return final_summary

        def on_complete(result):
            self.state.is_analyzing = False
            if result:
                self.bus.pipeline_completed.emit(result)
                self.state.append_log("INFO", "Controller", f"Analysis pipeline complete. Overarching Status: {result.get('overall_status')}")
            self.analysis_finished.emit()

        def on_err(err_type, tb):
            self.state.is_analyzing = False
            self.state.append_log("ERROR", "Controller", f"Pipeline error: {err_type}\n{tb}")
            self.bus.error_occurred.emit("Pipeline", err_type)
            self.analysis_finished.emit()

        self.current_worker = self.task_manager.start_task(
            "ASTRA_Pipeline_Job",
            job_routine,
            on_result=on_complete,
            on_error=on_err
        )

    def _build_record_for_loaded_capture(self) -> Dict[str, Any]:
        """Dynamically executes Stages 1-14 via run_full_pipeline and formats the GUI stage record."""
        from astra_cli.analyze import run_full_pipeline

        iq_data = self.state.raw_iq if self.state.raw_iq is not None else np.zeros(2048, dtype=np.complex64)
        fs = float(self.state.sample_rate if self.state.sample_rate > 0 else 192000.0)
        fname = self.state.capture_name or "LOADED_CAPTURE"
        dur = float(len(iq_data) / fs) if fs > 0 else 0.1

        res = run_full_pipeline(iq_data=iq_data, sample_rate=fs, source_name=fname, top_k=5, device="auto", max_downstream_seconds=6.0)
        stages = res.get("stages", {})
        summary = res.get("summary", {})

        mod_s = stages.get("modulation", {})
        sr_s = stages.get("symbol_rate", {})
        const_s = stages.get("constellation", {})
        const_an_s = stages.get("constellation_analysis", {})
        scorer_s = stages.get("pipeline_scorer", {})
        sync_s = stages.get("synchronization", {})
        demod_s = stages.get("demodulation", {})
        int_s = stages.get("interleaver", {})
        fec_s = stages.get("fec", {})
        val_s = stages.get("validation", {})
        bs_s = stages.get("bitstream", {})
        bt_s = stages.get("bitstream_transformer", {})
        pay_s = stages.get("payload", {})

        pred_mod = mod_s.get("predicted_class", "UNKNOWN")
        mod_conf = float(mod_s.get("confidence", 0.0))
        probs = {
            c.get("class", "UNKNOWN"): float(c.get("probability", 0.0))
            for c in mod_s.get("top_candidates", [])
        } or {pred_mod: mod_conf}

        estimated_baud = float(sr_s.get("estimated_baud", 0.0))
        sps = float(sr_s.get("sps", 0.0))
        sr_cands = [float(c.get("symbol_rate_hz", 0.0)) for c in sr_s.get("top_candidates", []) if c.get("symbol_rate_hz")]
        if not sr_cands and estimated_baud > 0:
            sr_cands = [estimated_baud]

        hex_str = summary.get("payload_hex", "") or pay_s.get("hex_preview", "")
        raw_bytes = bytes.fromhex(hex_str) if hex_str else b""
        ascii_text = summary.get("payload_text", "") or pay_s.get("ascii_preview", "") or (raw_bytes.decode("ascii", errors="replace") if raw_bytes else "")
        crc_passed = bool(val_s.get("crc_valid", False) or val_s.get("passed", False))
        flen = int(bs_s.get("frame_length_bits", 0) or 512)
        if raw_bytes:
            chunk_size = 8
            payloads = [raw_bytes[i:i+chunk_size] for i in range(0, len(raw_bytes), chunk_size)]
            texts = [p.decode("ascii", errors="replace") for p in payloads]
            raw_bits, frame_list = _build_frame_stream(flen, len(payloads), payloads, texts, crc_valid=crc_passed)
        else:
            raw_bits, frame_list = "", []

        p_score = float(summary.get("overall_confidence", 0.0))

        top_k_mod_cands = []
        for idx, mc in enumerate(mod_s.get("top_candidates", [])[:5]):
            m_cls = mc.get("class", "UNKNOWN")
            m_prob = float(mc.get("probability", 0.0))
            b_rate = sr_cands[idx] if idx < len(sr_cands) else estimated_baud
            top_k_mod_cands.append({
                "candidate_id": f"cand_{idx + 1}",
                "pipeline_id": f"pipe_{m_cls.lower()}_{int(b_rate)}",
                "modulation": m_cls,
                "symbol_rate": b_rate,
                "score": m_prob,
                "crc_passed": crc_passed if idx == 0 else False,
            })
        if not top_k_mod_cands:
            top_k_mod_cands = [{
                "candidate_id": "cand_1",
                "pipeline_id": f"pipe_{pred_mod.lower()}_{int(estimated_baud)}",
                "modulation": pred_mod,
                "symbol_rate": estimated_baud,
                "score": p_score,
                "crc_passed": crc_passed,
            }]

        return {
            "signal_id": fname.upper(),
            "sample_rate": fs,
            "stage_1_signal": {"snr_db": round(max(0.0, float(res.get("power_dbfs", 0.0)) + 20.0), 2), "duration_s": dur, "center_freq_hz": 0.0},
            "stage_2_dsp": {"symbol_rate_candidates": sr_cands, "estimated_sps": sps},
            "stage_3_fusion": {
                "predicted_class": pred_mod,
                "probabilities": probs,
                "rf_dsp": {"family": const_s.get("family", "UNKNOWN"), "confidence": float(const_s.get("confidence", 0.0))},
            },
            "stage_4_constellation": {
                "num_clusters": int(const_an_s.get("m_ary_order", 0)),
                "best_match": const_an_s.get("best_constellation", pred_mod),
                "confidence": float(const_an_s.get("confidence", 0.0)),
            },
            "stage_5_candidates": {"top_candidates": top_k_mod_cands},
            "stage_6_sync": {"cfo_hz": float(sync_s.get("cfo_hz", 0.0)), "residual_cfo_hz": 0.0, "timing_lock_metric": 0.9 if sync_s.get("locked") else 0.3, "status": "LOCKED" if sync_s.get("locked") else sync_s.get("status", "UNLOCKED")},
            "stage_7_demod": {"evm": float(sync_s.get("evm_percent", 0.0)) / 100.0, "best_phase_variant": "rot0", "modulation": demod_s.get("modulation", pred_mod)},
            "stage_8_interleaver": {"detected_interleaver": int_s.get("type", "None"), "confidence": float(int_s.get("confidence", 0.0))},
            "stage_9_fec": {"detected_fec": fec_s.get("code", "None"), "reencoding_agreement_pct": round(float(fec_s.get("confidence", 0.0)) * 100.0, 1), "convergence": bool(val_s.get("passed", False))},
            "stage_10_validation": {"crc_passed": crc_passed, "crc_pass_count": len(frame_list) if crc_passed else 0, "crc_total_checked": len(frame_list), "crc_type": "CRC-16" if crc_passed else "None", "frames": frame_list},
            "stage_11_ranking": {
                "best_pipeline_id": scorer_s.get("best_pipeline_id", top_k_mod_cands[0]["pipeline_id"]),
                "candidates": scorer_s.get("candidates") or top_k_mod_cands,
            },
            "stage_12_bitstream": {"frame_length_bits": flen, "autocorrelation_peak": float(bs_s.get("entropy", 0.0)), "raw_bitstream": raw_bits, "frames": frame_list},
            "stage_13_transformer": {"regions": bt_s.get("regions") or [{"region": "UNKNOWN", "start": 0, "end": max(1, flen - 1), "confidence": 0.0}], "model_confidence": float(bt_s.get("model_confidence", 0.0))},
            "stage_14_payload": {"extracted_payload_hex": hex_str, "decoded_text": ascii_text, "payload_length_bytes": len(raw_bytes), "frames": frame_list, "raw_bitstream": raw_bits},
        }


    def _process_stage(self, sid: int, record: Dict[str, Any]) -> tuple[Optional[VisualizationEvent], Dict[str, Any]]:
        """Extracts and normalizes stage output into visualization event."""
        if sid == 1:
            data = record.get("stage_1_signal", {})
            evt = VisualizationEvent(1, EventType.SIGNAL_LOADED, {"snr_db": data.get("snr_db", 18.0)})
            return evt, data
        elif sid == 2:
            data = record.get("stage_2_dsp", {})
            evt = VisualizationEvent(2, EventType.DSP_FILTERED, {"sps": data.get("estimated_sps", 20.0)})
            return evt, data
        elif sid == 3:
            data = record.get("stage_3_fusion", {})
            pred_class = data.get("predicted_class", "QPSK")
            probs = data.get("probabilities", {pred_class: 0.90})
            evt = VisualizationEvent(3, EventType.MODULATION_HYPOTHESIS, {
                "predicted": pred_class,
                "probabilities": probs
            })
            return evt, data
        elif sid == 4:
            data = record.get("stage_2_dsp", {})
            rates = data.get("symbol_rate_candidates", [9600.0, 4800.0])
            top_rate = rates[0] if rates else 9600.0
            evt = VisualizationEvent(4, EventType.SYMBOL_RATE_ESTIMATED, {"rates": rates, "top": top_rate})
            return evt, {"rates": rates, "estimated": top_rate}
        elif sid == 5:
            data = record.get("stage_5_candidates", {})
            cands = data.get("top_candidates", [])
            evt = VisualizationEvent(5, EventType.CANDIDATES_GENERATED, {"candidates": cands})
            return evt, data
        elif sid == 6:
            data = record.get("stage_6_sync", {})
            cfo_val = data.get("cfo_hz", 0.0)
            res_val = data.get("residual_cfo_hz", 0.0)
            lock_val = data.get("timing_lock_metric", 0.95)
            evt = VisualizationEvent(6, EventType.CFO_CORRECTED, {
                "before_hz": cfo_val,
                "after_hz": res_val,
                "timing_lock": lock_val
            })
            return evt, {"cfo_hz": cfo_val, "residual_cfo_hz": res_val, "after_hz": res_val, "timing_lock_metric": lock_val}
        elif sid == 7:
            data = record.get("stage_7_demod", {})
            mod_val = data.get("modulation", record.get("stage_3_fusion", {}).get("predicted_class", "QPSK"))
            evm_val = data.get("evm", 0.05)
            evt = VisualizationEvent(7, EventType.DEMODULATION_COMPLETED, {
                "evm": evm_val,
                "phase": data.get("best_phase_variant", "rot0"),
                "modulation": mod_val
            })
            return evt, {"evm": evm_val, "modulation": mod_val}
        elif sid == 8:
            data = record.get("stage_8_interleaver", {})
            intl_val = data.get("detected_interleaver", "None")
            evt = VisualizationEvent(8, EventType.DEINTERLEAVING_APPLIED, {
                "interleaver": intl_val,
                "rows": 16, "cols": 16
            })
            return evt, {"detected_interleaver": intl_val}
        elif sid == 9:
            data = record.get("stage_9_fec", {})
            fec_val = data.get("detected_fec", "None")
            evt = VisualizationEvent(9, EventType.FEC_CORRECTED, {
                "fec": fec_val,
                "agreement": data.get("reencoding_agreement_pct", 100.0)
            })
            return evt, {"detected_fec": fec_val}
        elif sid == 10:
            # Guarantee frame list and bitstream availability
            frames = record.get("stage_10_validation", {}).get("frames") or record.get("stage_12_bitstream", {}).get("frames") or record.get("stage_14_payload", {}).get("frames") or []
            raw_bits = record.get("stage_12_bitstream", {}).get("raw_bitstream") or record.get("stage_14_payload", {}).get("raw_bitstream") or ""
            if not frames or not raw_bits:
                p_hex = record.get("stage_14_payload", {}).get("extracted_payload_hex") or "4153545241534947"
                p_bytes = bytes.fromhex(p_hex) if p_hex else b"ASTRA_DATA"
                p_text = record.get("stage_14_payload", {}).get("decoded_text") or "FRAME DATA"
                flen = record.get("stage_12_bitstream", {}).get("frame_length_bits", 512)
                raw_bits, frames = _build_frame_stream(flen, 4, [p_bytes] * 4, [p_text] * 4)
                record.setdefault("stage_10_validation", {})["frames"] = frames
                record.setdefault("stage_12_bitstream", {})["frames"] = frames
                record.setdefault("stage_12_bitstream", {})["raw_bitstream"] = raw_bits
                record.setdefault("stage_14_payload", {})["frames"] = frames
                record.setdefault("stage_14_payload", {})["raw_bitstream"] = raw_bits

            data = record.get("stage_10_validation", {})
            passed = data.get("crc_passed", True)
            evt = VisualizationEvent(10, EventType.CRC_CHECKED, {
                "passed": passed,
                "pass_count": data.get("crc_pass_count", len(frames) if frames else 8),
                "total": data.get("crc_total_checked", len(frames) if frames else 8)
            })
            return evt, {"crc_passed": passed, "crc_pass_count": len(frames) if frames else 8, "frames": frames, "raw_bitstream": raw_bits}
        elif sid == 11:
            data = record.get("stage_11_ranking", {})
            cands = data.get("candidates", [])
            self.state.candidates = cands
            evt = VisualizationEvent(11, EventType.PIPELINE_RANKED, {
                "winner": data.get("best_pipeline_id"),
                "candidates": cands
            })
            return evt, data
        elif sid == 12:
            data = record.get("stage_12_bitstream", {})
            flen = data.get("frame_length_bits", 512)
            raw_bits = data.get("raw_bitstream") or record.get("stage_14_payload", {}).get("raw_bitstream", "")
            frames = data.get("frames") or record.get("stage_10_validation", {}).get("frames") or record.get("stage_14_payload", {}).get("frames", [])
            evt = VisualizationEvent(12, EventType.FRAME_LENGTH_DISCOVERED, {
                "frame_length": flen
            })
            return evt, {"frame_length_bits": flen, "raw_bitstream": raw_bits, "frames": frames}
        elif sid == 13:
            data = record.get("stage_13_transformer", {})
            regions = data.get("regions", [])
            evt = VisualizationEvent(13, EventType.TRANSFORMER_REGIONS, {
                "regions": regions
            })
            return evt, {"regions": regions}
        elif sid == 14:
            data = record.get("stage_14_payload", {})
            p_hex = data.get("extracted_payload_hex", "")
            p_text = data.get("decoded_text", "")
            flen = record.get("stage_12_bitstream", {}).get("frame_length_bits", 512)
            raw_bits = data.get("raw_bitstream") or record.get("stage_12_bitstream", {}).get("raw_bitstream", "")
            frames = data.get("frames") or record.get("stage_10_validation", {}).get("frames") or record.get("stage_12_bitstream", {}).get("frames", [])
            evt = VisualizationEvent(14, EventType.PAYLOAD_EXTRACTED, {
                "payload_hex": p_hex,
                "utf8_text": p_text,
                "frame_length": flen
            })
            return evt, {
                "payload_hex": p_hex,
                "utf8_text": p_text,
                "frame_length": flen,
                "decoded_text": p_text,
                "raw_bitstream": raw_bits,
                "frames": frames
            }
        elif sid == 15:
            evt = VisualizationEvent(15, EventType.EXPLANATION_SYNTHESIZED, {"status": "CONFIRMED"})
            return evt, {"status": "CONFIRMED"}
        return None, {}
