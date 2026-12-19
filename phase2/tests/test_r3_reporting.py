"""Automated tests for Phase-2 R3: Analyst Report, SigMF Export, and 50-Capture Batch Mode."""

from pathlib import Path
import numpy as np

from phase2.reporting import export_analyst_report, export_sigmf, load_sigmf, run_batch_folder


def _synth_qpsk(n_samples: int = 4096, fs: float = 96000.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    syms = ((rng.integers(0, 2, n_samples // 8) * 2 - 1) + 1j * (rng.integers(0, 2, n_samples // 8) * 2 - 1)) / np.sqrt(2.0)
    iq = np.repeat(syms, 8).astype(np.complex64)
    iq += 0.05 * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq))).astype(np.complex64)
    return iq


def test_r3_report_html_pdf_and_sigmf_roundtrip(tmp_path: Path):
    iq = _synth_qpsk()
    res = {
        "source_name": "unit_qpsk.iq",
        "final": {"modulation": "QPSK", "symbol_rate_hz": 12000.0, "overall_confidence": 0.94, "status": "CONFIRMED"},
        "stages": {
            "ingestion": {"snr_est_db": 18.5},
            "modulation": {"predicted": "QPSK", "confidence": 0.96, "top_k": [{"class": "QPSK", "probability": 0.96}, {"class": "BPSK", "probability": 0.03}]},
            "symbol_rate": {"estimated_hz": 12000.0},
            "synchronization": {"cfo_hz": 125.0},
            "validation": {"passed": True},
            "pipeline_scorer": {
                "best_pipeline_id": "pipe_qpsk_12k",
                "candidates": [
                    {"pipeline_id": "pipe_qpsk_12k", "modulation": "QPSK", "symbol_rate": 12000.0, "score": 0.95},
                    {"pipeline_id": "pipe_bpsk_12k", "modulation": "BPSK", "symbol_rate": 12000.0, "score": 0.21},
                ],
            },
            "bitstream_transformer": {
                "regions": [
                    {"type": "SYNC", "start": 0, "end": 16, "confidence": 0.99},
                    {"type": "HEADER", "start": 16, "end": 48, "confidence": 0.95},
                    {"type": "PAYLOAD", "start": 48, "end": 176, "confidence": 0.94},
                    {"type": "CRC", "start": 176, "end": 192, "confidence": 0.98},
                ]
            },
            "payload": {"ascii_preview": "ASTRA R3 TEST", "hex_preview": "4153545241", "byte_count": 24},
        },
    }

    rep = export_analyst_report(iq, 96000.0, res, tmp_path / "rep", "unit_qpsk")
    html_p = Path(rep["html"])
    pdf_p = Path(rep["pdf"])
    assert html_p.exists() and html_p.stat().st_size > 2000
    assert pdf_p.exists() and pdf_p.stat().st_size > 2000
    html_txt = html_p.read_text(encoding="utf-8")
    assert "REJECTED" in html_txt and "ASTRA R3 TEST" in html_txt and "SYNC" in html_txt and "CRC" in html_txt

    sig = export_sigmf(iq, 96000.0, res, tmp_path / "sigmf", "unit_qpsk")
    loaded_iq, loaded_fs, meta = load_sigmf(sig["sigmf_meta"])
    assert loaded_fs == 96000.0
    assert len(loaded_iq) == len(iq)
    assert meta["global"]["astra:recovery"]["modulation"] == "QPSK"


def test_r3_batch_50_captures(tmp_path: Path):
    in_dir = tmp_path / "batch_in"
    in_dir.mkdir()
    iq = _synth_qpsk(2048, 96000.0)
    for i in range(50):
        np.save(in_dir / f"cap_{i + 1:02d}.npy", iq)

    out = run_batch_folder(in_dir, tmp_path / "batch_out", limit=50, fast_triage=True, export_reports=False, export_sigmf_files=True)
    assert out["count"] == 50
    assert Path(out["csv_path"]).exists()
    assert Path(out["json_path"]).exists()
    assert Path(out["html_path"]).exists()
