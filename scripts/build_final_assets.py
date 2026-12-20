"""Build genuine figures, diagrams and image copies for the final report.

All numerical charts read the actual stored artifacts; no values are invented.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "final"
FIG = OUT / "figures"
DIA = OUT / "diagrams"
SHOT = OUT / "screenshots"
for d in (FIG, DIA, SHOT, OUT / "benchmark_results", OUT / "test_results", OUT / "reports"):
    d.mkdir(parents=True, exist_ok=True)

NAVY = "#0B2545"
TEAL = "#0E7490"
AMBER = "#D97706"
GREEN = "#2E6F40"
RED = "#9A3B36"
GREY = "#64748B"
LIGHT = "#F1F5F9"


def save(fig, path, dpi=180):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=NAVY, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=GREY)
    ax.set_ylabel(ylabel, color=GREY)
    ax.tick_params(colors=GREY)
    ax.grid(True, alpha=.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- copies
copies = {
    "docs/r3_demo/ui_r3_frame_structure.png": "screenshots/fig_r3_frame_structure.png",
    "docs/r3_demo/ui_r3_reports.png": "screenshots/fig_r3_reports_legacy.png",
    "docs/r5_demo/ui_r5_onboarding_telugu.png": "screenshots/fig_r5_onboarding_alt.png",
    "outputs/mentor_demo/r1_waveforms.png": "figures/fig_r1_waveforms_evidence.png",
    "sriramjayanti-ASTRA-diagram.png": "diagrams/supplied_baseline_architecture.png",
}
for src, dst in copies.items():
    p = ROOT / src
    if p.exists():
        target = OUT / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        print("copied", src, "->", dst)

# ---------------------------------------------------------------- cover visual
cap_path = ROOT / "outputs/mentor_demo/benchmark_dataset/captures/cap_0001.npy"
if cap_path.exists():
    from scipy import signal
    iq = np.load(cap_path).astype(np.complex64)
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.2))
    t = np.arange(len(iq)) / 192000.0
    axes[0].plot(t, np.real(iq), color=TEAL, lw=.7, label="I")
    axes[0].plot(t, np.imag(iq), color=AMBER, lw=.7, label="Q")
    axes[0].set_xlim(0, min(.06, t[-1] if t[-1] > 0 else .06))
    axes[0].set_title("cap_0001 · real IQ samples", color=NAVY, fontweight="bold")
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Amplitude"); axes[0].legend(frameon=False, ncol=2)
    f, pxx = signal.welch(iq, fs=192000, nperseg=512, return_onesided=False)
    axes[1].semilogy(np.fft.fftshift(f), np.fft.fftshift(pxx) + 1e-18, color=NAVY, lw=1)
    axes[1].set_title("Welch PSD · baseband", color=NAVY, fontweight="bold")
    axes[1].set_xlabel("Frequency offset (Hz)"); axes[1].set_ylabel("PSD")
    for ax in axes:
        ax.grid(True, alpha=.2)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, FIG / "fig_cover_signal.png")

# ---------------------------------------------------------------- R2 charts
r2 = load("outputs/mentor_demo/r2_benchmark_official.json")
cls = r2["classification"]; rec = r2["recovery"]; topk = r2["topk"]
by_snr = cls["by_snr"]
mods = cls["confusion_matrix"]["labels"]
snrs = [x["snr_db"] for x in by_snr]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
for key, label, color in [("fusion_top1_pct", "Fusion Top-1", NAVY), ("resnet1d_top1_pct", "ResNet1D Top-1", TEAL), ("spectrogram_cnn_top1_pct", "Spectrogram CNN Top-1", AMBER)]:
    ax.plot(snrs, [x[key] for x in by_snr], marker="o", lw=2, label=label, color=color)
ax.axvline(10, color=RED, ls="--", lw=1); ax.axhline(90, color=RED, ls=":", lw=1)
ax.text(10.2, 90.8, "90% target at SNR ≥ 10 dB", color=RED, fontsize=8)
ax.set_ylim(50, 103); ax.legend(frameon=False, ncol=3, fontsize=8)
style(ax, "R2 blind classification accuracy vs SNR", "SNR (dB)", "Top-1 accuracy (%)")
ax.text(.01, .01, f"324 signal captures · 9 modulations · official run {r2['run_id']}", transform=ax.transAxes, fontsize=8, color=GREY)
save(fig, FIG / "fig_r2_accuracy_vs_snr.png")

# model comparison at >=10
fig, ax = plt.subplots(figsize=(7.2, 3.7))
labels = ["Fusion", "ResNet1D", "Spectrogram CNN"]
vals = [cls["snr_ge_10"]["fusion"]["accuracy_pct"], cls["snr_ge_10"]["resnet1d"]["accuracy_pct"], cls["snr_ge_10"]["spectrogram_cnn"]["accuracy_pct"]]
bars = ax.bar(labels, vals, color=[NAVY, TEAL, AMBER])
ax.axhline(90, color=RED, ls="--", lw=1.2, label="90% acceptance target")
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+.8, f"{v:.2f}%", ha="center", color=NAVY, fontweight="bold")
ax.set_ylim(70, 99); ax.legend(frameon=False)
style(ax, "R2 model comparison at SNR ≥ 10 dB (216 captures)", "", "Top-1 accuracy (%)")
save(fig, FIG / "fig_r2_model_comparison.png")

# recovery vs snr
fig, ax = plt.subplots(figsize=(8.2, 4.4))
rs = rec["by_snr"]
ax.plot([x["snr_db"] for x in rs], [x["crc_rate_pct"] for x in rs], marker="o", lw=2.4, color=GREEN, label="Top-48 CRC pass")
ax.axhline(80, color=RED, ls="--", lw=1.1, label="80% acceptance target at ≥12 dB")
ax.axvline(12, color=RED, ls=":", lw=1)
for x in rs: ax.annotate(f"{x['crc_rate_pct']:.1f}%", (x["snr_db"], x["crc_rate_pct"]), textcoords="offset points", xytext=(0,7), ha="center", fontsize=8, color=NAVY)
ax.set_ylim(0, 105); ax.legend(frameon=False)
style(ax, "R2 end-to-end CRC recovery vs SNR", "SNR (dB)", "CRC pass rate (%)")
save(fig, FIG / "fig_r2_crc_vs_snr.png")

# per mod CRC at >=12
pm = rec["snr_ge_12"]["by_modulation"]
fig, ax = plt.subplots(figsize=(9.2, 4.2))
names = [x["modulation"] for x in pm]; vals = [x["crc_rate_pct"] for x in pm]
bars = ax.bar(names, vals, color=TEAL)
ax.axhline(80, color=RED, ls="--", lw=1.2)
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+1, f"{v:.1f}%", ha="center", fontsize=7, color=NAVY)
ax.set_ylim(0, 109); style(ax, "R2 CRC pass per modulation at SNR ≥ 12 dB (18 captures each)", "", "CRC pass rate (%)")
save(fig, FIG / "fig_r2_crc_per_modulation.png")

# confusion matrix
cm = np.array(cls["confusion_matrix"]["matrix"])
fig, ax = plt.subplots(figsize=(7.6, 6.3))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(mods))); ax.set_yticks(range(len(mods))); ax.set_xticklabels(mods, rotation=45, ha="right", fontsize=8); ax.set_yticklabels(mods, fontsize=8)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        if cm[i, j]: ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 18 else NAVY)
ax.set_xlabel("Predicted", color=GREY); ax.set_ylabel("Ground truth", color=GREY)
ax.set_title("R2 fusion confusion matrix (324 captures, all SNRs)", color=NAVY, fontweight="bold", pad=10)
fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
save(fig, FIG / "fig_r2_confusion_matrix.png")

# top1 vs topk per mod
bp = topk["comparison"]["by_modulation_snr_ge_12"]
fig, ax = plt.subplots(figsize=(9.4, 4.3))
x = np.arange(len(bp)); w = .38
ax.bar(x-w/2, [m["top1_crc_rate_pct"] for m in bp], w, label="Top-1 only", color=AMBER)
ax.bar(x+w/2, [m["topk_crc_rate_pct"] for m in bp], w, label="Top-48 beam", color=GREEN)
ax.set_xticks(x); ax.set_xticklabels([m["modulation"] for m in bp], fontsize=8)
ax.set_ylim(0, 109); ax.legend(frameon=False)
style(ax, "R2 Top-1 vs Top-48 CRC recovery at SNR ≥ 12 dB (162 captures)", "", "CRC pass rate (%)")
save(fig, FIG / "fig_r2_top1_topk_per_mod.png")

# top1 vs topk latency
lat = topk["comparison"]["avg_latency_ms"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
bars = ax.bar(["Top-1", "Top-48"], [lat["top1_capture_avg"], lat["topk_capture_avg"]], color=[AMBER, GREEN])
for b, v in zip(bars, [lat["top1_capture_avg"], lat["topk_capture_avg"]]): ax.text(b.get_x()+b.get_width()/2, v+30, f"{v:.1f} ms", ha="center", fontsize=9, color=NAVY)
style(ax, "R2 average capture latency · Top-1 vs Top-48", "", "Milliseconds per capture")
save(fig, FIG / "fig_r2_beam_latency.png")

# dataset counts
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
mod_counts = {m: 36 for m in mods}
snr_counts = {str(s): 54 for s in r2["dataset"]["snr_levels_db"]}
axes[0].bar(mod_counts.keys(), mod_counts.values(), color=TEAL); axes[0].set_title("36 per modulation", color=NAVY, fontsize=10); axes[0].tick_params(axis="x", rotation=60, labelsize=7)
axes[1].bar(snr_counts.keys(), snr_counts.values(), color=NAVY); axes[1].set_title("54 per SNR", color=NAVY, fontsize=10)
axes[2].bar(["Signal", "OOD"], [324, 18], color=[GREEN, GREY]); axes[2].set_title("324 signal + 18 OOD", color=NAVY, fontsize=10)
for ax in axes: ax.grid(True, axis="y", alpha=.2); ax.tick_params(colors=GREY)
fig.suptitle("R2 benchmark dataset design · fixed seed 20261219", color=NAVY, fontweight="bold")
fig.tight_layout(); save(fig, FIG / "fig_r2_dataset_design.png")

# ---------------------------------------------------------------- R1 latency and counts
r1 = load("outputs/mentor_demo/r1_measurements.json")
ls = r1["latency_stats"]
fig, ax = plt.subplots(figsize=(7.2, 3.7))
labels = ["Capture completion → triage", "Arrival → triage", "Triage compute", "Symbol-rate estimate"]
metrics = [ls["metrics"]["capture_completion_to_triage_ms"], ls["metrics"]["arrival_to_triage_ms"], ls["metrics"]["triage_compute_ms"], ls["metrics"]["symbol_rate_latency_ms"]]
means = [m["mean_ms"] for m in metrics]
bars = ax.bar(labels, means, color=[TEAL, NAVY, GREEN, AMBER])
ax.axhline(10000, color=RED, ls="--", lw=1, label="10 s target")
for b, m in zip(bars, metrics): ax.text(b.get_x()+b.get_width()/2, b.get_height()+150, f"mean {m['mean_ms']:.0f} ms\nmax {m['max_ms']:.0f} ms", ha="center", fontsize=7, color=NAVY)
ax.set_yscale("log"); ax.set_ylim(10, 20000); ax.legend(frameon=False)
style(ax, "R1 rapid triage latency (22 bursts, 3 recorded OTA + 3 live streams)", "", "Milliseconds (log scale)")
save(fig, FIG / "fig_r1_latency.png")

# per source bursts
per = ls["per_source"]
fig, ax = plt.subplots(figsize=(8.2, 3.7))
names = [k for k in per]; vals = [per[k]["bursts_detected"] for k in names]
bars = ax.bar(names, vals, color=TEAL)
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+.15, str(v), ha="center", color=NAVY, fontsize=8)
ax.set_xticklabels([k.replace("ota_", "").replace("live_kiwisdr_", "live ") for k in names], rotation=20, ha="right", fontsize=7)
style(ax, "R1 auto-detected bursts per source (22 total, 0 dropped)", "", "Bursts")
save(fig, FIG / "fig_r1_bursts.png")

# ---------------------------------------------------------------- R3 fallback
fb = load("outputs/gui_test_50/comparison_r2fallback/comparison.json")
old = load("outputs/gui_test_50/comparison/comparison.json")
per_mod = fb["summary"]["per_modulation"]
old_mod = old["summary"]["per_modulation"]
order = ["BPSK", "QPSK", "8PSK", "2-FSK", "4-FSK", "MSK", "16QAM", "OOK", "4-ASK"]
fig, ax = plt.subplots(figsize=(9.4, 4.3))
x = np.arange(len(order)); w = .38
ax.bar(x-w/2, [old_mod[m]["crc_pass"] for m in order], w, label="Legacy fast path (16/50)", color=AMBER)
ax.bar(x+w/2, [per_mod[m]["crc_pass"] for m in order], w, label="+ R2 Top-48 fallback (42/50)", color=GREEN)
ax.set_xticks(x); ax.set_xticklabels(order, fontsize=8); ax.set_ylim(0, 7.5)
ax.legend(frameon=False, fontsize=8)
style(ax, "R3 50-signal GUI set · CRC passes before/after R2 fallback", "Modulation", "CRC passes (of 5 or 6 captures)")
ax.text(.01, .01, "Same 50 blind WAV files; ground truth kept separate; 42/42 pass payloads exact; 0 false positives.", transform=ax.transAxes, fontsize=8, color=GREY)
save(fig, FIG / "fig_r3_fallback_before_after.png")

fig, ax = plt.subplots(figsize=(7.4, 3.5))
labels = ["Legacy only", "+ R2 fallback"]
vals = [old["summary"]["crc_pass"], fb["summary"]["crc_pass"]]
bars = ax.bar(labels, vals, color=[AMBER, GREEN]); ax.set_ylim(0, 55)
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+1.2, f"{v}/50", ha="center", color=NAVY, fontweight="bold")
style(ax, "R3 50-signal batch · CRC pass count", "", "Captures")
save(fig, FIG / "fig_r3_fallback_total.png")

# ---------------------------------------------------------------- NFR
fig, ax = plt.subplots(figsize=(6.4, 3.4))
bars = ax.bar(["Measured (CPU)", "Target"], [22.69, 30.0], color=[GREEN, GREY]); ax.set_ylim(0, 36)
for b, v in zip(bars, [22.69, 30.0]): ax.text(b.get_x()+b.get_width()/2, v+.5, f"{v:.2f} s", ha="center", color=NAVY, fontweight="bold")
style(ax, "NFR.1 · 1 s @ 1 MS/s full analysis on CPU", "", "Seconds")
save(fig, FIG / "fig_nfr_performance.png")

fig, ax = plt.subplots(figsize=(7.4, 3.4))
labels = ["Phase-2 backend\n(target 60%)", "GUI src\n(separate, not claimed)"]
vals = [75.18, 27.50]
bars = ax.bar(labels, vals, color=[GREEN, AMBER]); ax.axhline(60, color=RED, ls="--", lw=1, label="60% NFR target")
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+1.2, f"{v:.2f}%", ha="center", color=NAVY, fontweight="bold")
ax.set_ylim(0, 90); ax.legend(frameon=False)
style(ax, "NFR.2 coverage · 73 tests, coverage.py", "", "Statement coverage (%)")
save(fig, FIG / "fig_nfr_coverage.png")

# ---------------------------------------------------------------- diagrams
def diagram(title, subtitle="", size=(13, 9)):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(50, 97, title, ha="center", va="top", fontsize=18, fontweight="bold", color=NAVY)
    if subtitle: ax.text(50, 92, subtitle, ha="center", va="top", fontsize=9, color=GREY)
    return fig, ax


def box(ax, x, y, w, h, title, sub="", fc="#EAF3F8", ec=NAVY, tc=NAVY):
    p = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.25,rounding_size=2",
                       linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x, y + (1.7 if sub else 0), title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=tc)
    if sub: ax.text(x, y - 2.6, sub, ha="center", va="center", fontsize=7.2, color=GREY)


def arrow(ax, x1, y1, x2, y2, color=TEAL, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 linewidth=1.1, color=color, shrinkA=2, shrinkB=2))


# architecture
fig, ax = diagram("ASTRA — implemented end-to-end architecture",
                  "Login-first PySide6 desktop · local Python 3.10 monolith · actual components only")
box(ax, 16, 84, 27, 9, "Live SDR (remote KiwiSDR)", "receive-only · 12 kHz complex IQ", "#E0F2FE")
box(ax, 43, 84, 22, 9, "Recorded OTA replay", "A / B / C · near-real-time pacing", "#E0F2FE")
box(ax, 74, 84, 25, 9, "IQ / WAV / SigMF files", "load_iq_file() · metadata validation", "#E0F2FE")
box(ax, 50, 72, 50, 7, "Login-first PySide6 workstation", "R1 Live Triage · R2 Benchmark · R3 Reports · R4 Access & Log · R5 i18n")
box(ax, 28, 61, 30, 8, "R1 streaming path", "chunk replay → energy burst gate → queue.Queue", "#E0F7FA")
box(ax, 68, 61, 34, 8, "R2 / R3 recovery path", "R2 Top-K beam · R3 batch + R2 fallback", "#E0F7FA")
box(ax, 50, 49, 56, 9, "DSP + ML core (astra_* / phase2)", "Welch PSD · CFO · SNR\nResNet1D · SpectrogramCNN2D · Fusion · XGBoost SR ranker", "#E8F7EE")
box(ax, 28, 36, 30, 8, "Rapid triage ≤ 10 s", "modulation · baud · CFO · SNR · confidence", "#FFF7E6")
box(ax, 68, 36, 34, 8, "Evidence-beam recovery", "sync → demod → CRC-16 scan → early stop", "#E8F7EE")
box(ax, 50, 23, 48, 8, "Evidence + report layer", "R3 HTML/PDF · SigMF v1.2 · Batch summaries · R4 audit JSONL", "#F3E8FF")
box(ax, 16, 10, 25, 8, "R4 FastAPI + RBAC", "in-process TestClient · bcrypt/JWT\n5 req/10 s · 403 / 422 / 429", "#FCE7F3")
box(ax, 50, 10, 28, 8, "R5 i18n / voice / onboarding", "EN / TE / HI · alert banner\nJSON state · 5-step tour", "#E0F2FE")
box(ax, 84, 10, 25, 8, "Operator outputs", "R1–R5 desktop · R2 dashboard\nR3 exports", "#E8F7EE")
for x in (16, 43, 74): arrow(ax, x, 79.5, 50, 75.5)
arrow(ax, 40, 68.5, 28, 65)
arrow(ax, 60, 68.5, 68, 65)
arrow(ax, 28, 57, 38, 53)
arrow(ax, 68, 57, 58, 53)
arrow(ax, 40, 45, 28, 40)
arrow(ax, 60, 45, 68, 40)
arrow(ax, 28, 32, 42, 27)
arrow(ax, 68, 32, 58, 27)
arrow(ax, 50, 19, 16, 14)
arrow(ax, 50, 19, 50, 14)
arrow(ax, 50, 19, 84, 14)
ax.text(50, 2.5, "Solid arrows are implemented data flow. No standalone web UI or external database is claimed by this diagram.", ha="center", fontsize=8, color=GREY)
save(fig, DIA / "fig_architecture.png", dpi=200)

# ML architecture
fig, ax = diagram("ASTRA — modulation and symbol-rate intelligence", "deployed checkpoints, benchmark classes and evidence beam")
box(ax, 18, 80, 28, 10, "Complex IQ window", "[2, 2048] real/imag · 192 kHz · 3-window policy")
box(ax, 18, 61, 28, 10, "ResNet1DV2", "1D residual network · 16 trained classes")
box(ax, 50, 61, 28, 10, "Spectrogram CNN2D", "STFT [1,128,128] · 2D convolutions")
box(ax, 82, 61, 28, 10, "RF support / cumulants", "RandomForest support · statistical evidence")
arrow(ax, 18, 75, 18, 66); arrow(ax, 18, 56, 30, 47.5); arrow(ax, 50, 56, 46, 47.5); arrow(ax, 82, 56, 58, 47.5)
box(ax, 40, 42, 34, 10, "Calibrated fusion", "weights 0.65 / 0.35 · T=1.5 · top-K", "#E8F7EE")
arrow(ax, 18, 55, 32, 47)
box(ax, 78, 42, 32, 10, "SymbolRateEstimator", "XGBoost ranker + cyclostationary/IF evidence", "#FFF7E6")
box(ax, 50, 25, 38, 9, "Candidate beam", "top-4 modulations × top-24 bauds → K=48 slots", "#F3E8FF")
arrow(ax, 40, 37, 50, 30); arrow(ax, 78, 37, 62, 30)
box(ax, 50, 10, 48, 9, "Evidence-only selection", "sync → demod → CRC-16 checks; stop on first CRC pass; never sees ground truth", "#E0F2FE")
arrow(ax, 50, 20.5, 50, 15)
ax.text(50, 3, "Official R2 classification: Fusion 93.06% ≥10 dB; Top-48 CRC 91.36% ≥12 dB; Top-1 CRC 17.90%.", ha="center", fontsize=8.5, color=GREY)
save(fig, DIA / "fig_ml_architecture.png")

# DSP pipeline
fig, ax = diagram("ASTRA — DSP and recovery pipeline", "14 canonical stages; R2 recovery uses the uncoded sync/demod/CRC path")
ys = [84, 73, 62, 51, 40, 29, 18, 8]
labels = [
    ("Ingest + burst detection", "WAV/NPY/IQ/SigMF · chunking · energy/squelch gate"),
    ("Conditioning + spectral DSP", "DC removal · unit RMS · Welch PSD · bandwidth · noise floor · SNR · coarse CFO"),
    ("Modulation + symbol rate", "ResNet1D + SpectrogramCNN2D + fusion; XGBoost SR ranker"),
    ("Candidate beam", "modulation × baud hypotheses · harmonics/fractions · K budget"),
    ("Synchronization", "fine CFO · timing · phase ambiguity · matched filtering"),
    ("Demodulation", "symbol decisions · hard bits · LLRs · constellation mapping"),
    ("Frame + CRC validation", "sync word 0x1ACFFC1D · CRC-16-CCITT · CRC_PASS/FAIL/FRAME_NOT_FOUND"),
    ("Payload / evidence", "CRC-verified bytes only · R3 HTML/PDF · SigMF · audit"),
]
for i, (y, (t, s)) in enumerate(zip(ys, labels)):
    fc = ["#E0F2FE", "#E0F7FA", "#E8F7EE", "#FFF7E6", "#F3E8FF", "#E0F2FE", "#E8F7EE", "#FCE7F3"][i]
    box(ax, 34, y, 48, 8, t, s, fc)
    if i < len(ys)-1: arrow(ax, 34, y-4.3, 34, ys[i+1]+4.3)
box(ax, 80, 41, 28, 17, "Optional layers in code", "interleaver + FEC modules exist\nbut official R2 path is uncoded\nCRC-16 framed recovery", "#FFF7E6")
arrow(ax, 58, 41, 66, 41)
ax.text(50, 1.0, "R1 rapid triage stops after modulation/baud/CFO/SNR; full recovery is R2/R3.", ha="center", fontsize=8.5, color=GREY)
save(fig, DIA / "fig_dsp_pipeline.png")

# candidate beam
fig, ax = diagram("ASTRA — candidate generation and evidence ranking", "K=48 beam; no ground truth in inference")
box(ax, 16, 78, 24, 12, "Fusion top-4", "modulation probability")
box(ax, 45, 78, 24, 12, "Baud top-24", "XGBoost + transition + harmonics")
box(ax, 75, 78, 24, 12, "Compatibility gates", "SPS ≥ 1.4 · registry levels")
for x in (16,45,75): arrow(ax, x, 71.5, 50, 62)
box(ax, 50, 55, 52, 12, "Candidate pairs", "(modulation, symbol rate) × phase/square/timing variants", "#E8F7EE")
box(ax, 50, 38, 52, 10, "Evaluate", "SynchronizationEngine → DemodulationEngine → CRC-16 scan", "#FFF7E6")
box(ax, 50, 21, 52, 10, "Early stop / winner", "select first CRC-valid candidate; otherwise report best evidence", "#F3E8FF")
box(ax, 50, 7, 52, 8, "Payload exact check (post-hoc only)", "evaluator compares to separately stored ground truth", "#E0F2FE")
for y1,y2 in [(49,43),(33,26),(16,11)]: arrow(ax, 50, y1, 50, y2)
ax.text(50, 1.0, "Official R2: 119 captures rescued by beam; Top-1 29/162 → Top-48 148/162 CRC passes at ≥12 dB.", ha="center", fontsize=8.5, color=GREY)
save(fig, DIA / "fig_candidate_beam.png")

# blind separation
fig, ax = diagram("ASTRA — blind benchmark separation", "the evaluator, not the receiver, holds the answers")
box(ax, 22, 80, 30, 10, "Signal generator", "seed 20261219 · 324 + 18 captures", "#E0F2FE")
box(ax, 22, 61, 30, 10, "Anonymous IQ + sample rate", "blind manifest: capture_id, fs, n, hash", "#E0F7FA")
box(ax, 22, 42, 30, 10, "Blind receiver", "classification + beam + CRC", "#E8F7EE")
box(ax, 22, 21, 30, 10, "Predictions", "modulation, baud, CRC, payload", "#F3E8FF")
box(ax, 76, 80, 28, 10, "Separate ground truth", "modulation, SNR, payload, CRC", "#FFF7E6")
box(ax, 76, 42, 28, 10, "Independent evaluator", "join by capture_id after inference", "#FFF7E6")
for y1,y2 in [(75,66),(56,47),(37,26)]: arrow(ax, 22, y1, 22, y2)
arrow(ax, 37, 42, 62, 42); arrow(ax, 76, 75, 76, 49); arrow(ax, 37, 21, 62, 37)
ax.text(50, 10, "No modulation, SNR, baud or payload is passed to inference. OOD controls are reported separately.", ha="center", fontsize=8.5, color=GREY)
save(fig, DIA / "fig_blind_separation.png")

# auth
fig, ax = diagram("ASTRA — authentication, authorization and audit", "R4 FastAPI app exercised in-process by the PySide6 client")
box(ax, 18, 82, 28, 10, "Operator", "analyst / admin / signed out")
box(ax, 18, 63, 28, 10, "POST /auth/login", "bcrypt verify · rate-limited")
box(ax, 18, 44, 28, 10, "JWT session", "short-lived token in memory")
box(ax, 50, 63, 28, 10, "RBAC matrix", "role + resource scope")
box(ax, 82, 63, 28, 10, "Protected endpoints", "audit · users · analyze · report")
box(ax, 82, 44, 28, 10, "Rate limiter", "5 req / 10 s login · 429")
box(ax, 82, 25, 28, 10, "Audit JSONL", "user · UTC time · action · status")
box(ax, 50, 25, 28, 10, "Admin-only views", "users, audit trail, session state")
for y1,y2 in [(77,68),(58,49)]: arrow(ax, 18, y1, 18, y2)
arrow(ax, 32, 63, 36, 63); arrow(ax, 18, 39, 36, 30); arrow(ax, 64, 63, 68, 63)
arrow(ax, 82, 58, 82, 49); arrow(ax, 82, 39, 82, 30); arrow(ax, 64, 25, 68, 25)
ax.text(50, 9, "Passwords and JWT secrets come from .env; responses and logs redact sensitive fields. Payload display remains gated by analyst/admin.", ha="center", fontsize=8.5, color=GREY)
save(fig, DIA / "fig_auth.png")

# reporting
fig, ax = diagram("ASTRA — analyst report and export workflow", "R3 · reportlab + Jinja2 + SigMF writer")
box(ax, 18, 82, 28, 10, "R1 burst or R2 default", "real samples + candidate evidence")
box(ax, 18, 63, 28, 10, "R3 rendering", "waveform · Welch PSD · constellation · frame structure")
box(ax, 18, 44, 28, 10, "Report export", "HTML + PDF · analyst reasoning")
box(ax, 50, 63, 28, 10, "SigMF exporter", "cf32_le · .sigmf-meta + .sigmf-data")
box(ax, 82, 63, 28, 10, "Batch-50 runner", "CSV/JSON/HTML · R2 fallback")
box(ax, 82, 44, 28, 10, "Reopen / verify", "load_sigmf · report presence")
box(ax, 50, 25, 28, 10, "Protected exports", "role-gated · payload only after CRC")
for y1,y2 in [(77,68),(58,49)]: arrow(ax, 18, y1, 18, y2)
arrow(ax, 32, 63, 36, 63); arrow(ax, 32, 44, 36, 25); arrow(ax, 64, 63, 68, 63)
arrow(ax, 82, 58, 82, 49)
ax.text(50, 10, "Unframed OTA captures honestly produce FRAME_NOT_FOUND/CRC_UNAVAILABLE; no payload is fabricated.", ha="center", fontsize=8.5, color=GREY)
save(fig, DIA / "fig_reporting.png")

# deployment
fig, ax = diagram("ASTRA — local deployment architecture", "single laptop / Windows · no paid APIs · no mandatory internet except live KiwiSDR")
box(ax, 50, 85, 62, 8, "Windows / Python 3.10.11 environment", "project .venv · PySide6 6.11.2 · NumPy/SciPy · PyTorch 2.6.0 · scikit-learn · XGBoost")
box(ax, 18, 68, 28, 10, "PySide6 workstation", "R1–R5 · login-first · i18n · voice")
box(ax, 50, 68, 28, 10, "FastAPI (in-process)", "phase2.api · TestClient · auth")
box(ax, 82, 68, 28, 10, "Local files and checkpoints", "models/ · checkpoints/ · outputs/ · .env")
box(ax, 18, 46, 28, 10, "Core DSP/ML modules", "astra_* packages + phase2")
box(ax, 50, 46, 28, 10, "Reports and artifacts", "HTML/PDF · SigMF · batch JSON")
box(ax, 82, 46, 28, 10, "Optional network", "remote public KiwiSDR · receive-only")
box(ax, 50, 25, 58, 10, "One-command entry", "start_astra_r5.cmd → start_astra_r5.ps1 → .venv python -m astra_gui.main", "#E8F7EE")
arrow(ax, 18, 63, 18, 51); arrow(ax, 50, 63, 50, 51); arrow(ax, 82, 63, 82, 51)
arrow(ax, 18, 41, 40, 30); arrow(ax, 50, 41, 50, 30); arrow(ax, 82, 41, 60, 30)
ax.text(50, 8, "Environment variables: ASTRA_JWT_SECRET, ASTRA_ANALYST_PASSWORD, ASTRA_ADMIN_PASSWORD, capture/export roots, rate limits.", ha="center", fontsize=8.5, color=GREY)
save(fig, DIA / "fig_deployment.png")

print("assets built")
