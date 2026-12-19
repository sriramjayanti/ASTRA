"""
R3 Live Demo Script (MC-3):
  1. Exports HTML + PDF Analyst Report + SigMF for one capture
  2. Runs Batch Mode on 50 captures and outputs summary CSV/JSON/HTML
"""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astra_cli.analyze import run_full_pipeline
from phase2.reporting import export_analyst_report, export_sigmf, load_sigmf, run_batch_folder


def main():
    out_root = ROOT / "docs" / "r3_demo"
    batch_in = out_root / "batch_50_inputs"
    batch_in.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    syms = ((rng.integers(0, 2, 512) * 2 - 1) + 1j * (rng.integers(0, 2, 512) * 2 - 1)) / np.sqrt(2.0)
    iq = np.repeat(syms, 8).astype(np.complex64)

    # 1. Single-capture Report + SigMF
    res = run_full_pipeline(iq_data=iq, sample_rate=96000.0, source_name="r3_demo_qpsk.iq", top_k=5, device="auto", fast_triage=True)
    rep = export_analyst_report(iq, 96000.0, res, out_root / "single_report", "r3_demo_qpsk")
    sig = export_sigmf(iq, 96000.0, res, out_root / "single_report", "r3_demo_qpsk")
    _, fs_reloaded, _ = load_sigmf(sig["sigmf_meta"])
    print(f"[R3-1] Single Report HTML: {rep['html']}")
    print(f"[R3-1] Single Report PDF : {rep['pdf']}")
    print(f"[R3-4] SigMF Exported & Reloaded OK (fs={fs_reloaded:.0f} Hz): {sig['sigmf_meta']}")

    # 2. 50-capture Batch Mode
    for i in range(50):
        noisy = iq + (0.04 * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))).astype(np.complex64)
        np.save(batch_in / f"capture_{i + 1:02d}.npy", noisy)

    summary = run_batch_folder(batch_in, out_root / "batch_50_output", limit=50, fast_triage=True, export_reports=False, export_sigmf_files=True)
    print(f"[R3-3] Batch 50 Complete: {summary['count']} files in {summary['elapsed_s']}s | CRC Pass: {summary['crc_pass_count']}/{summary['count']}")
    print(f"[R3-3] Summary HTML: {summary['html_path']}")
    print(f"[R3-3] Summary CSV : {summary['csv_path']}")


if __name__ == "__main__":
    main()
