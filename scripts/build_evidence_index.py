"""Generate root EVIDENCE.md, SCREENSHOT_INDEX.md, DOCUMENTATION_SOURCE.md and audit."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))
import scripts.build_final_docs as bd

bd.parse_source()
pm = json.loads((ROOT / ".cache" / "page_map.json").read_text(encoding="utf-8"))
page_map = pm["headings"]; fig_pages = pm["figures"]; tab_pages = pm["tables"]
pages = pm["pages"]

# ---- extract requirement matrix tables
tables = {block["key"]: block["rows"] for block in bd.BLOCKS if block["type"] == "table"}
ra = tables["matrix_a"]; rb = tables["matrix_b"]
# drop headers and separator-like rows
ra_rows = [r for r in ra if re.fullmatch(r"R\d+\.\d+|NFR\.\d+", r[0])]
rb_rows = [r for r in rb if re.fullmatch(r"R\d+\.\d+|NFR\.\d+", r[0])]
A = {r[0]: r for r in ra_rows}; B = {r[0]: r for r in rb_rows}
ids = [r[0] for r in ra_rows]
assert len(ids) == 24, len(ids)
assert set(ids) == set(B), set(ids) ^ set(B)

# ---- EVIDENCE.md
lines = ["# HWA26-WM33 | ASTRA Phase-2 evidence index", "",
         "Release baseline: **Git commit `33a83dc` (tag `phase2-final`)**. ",
         "This index combines the implementation, tests, measured artifacts, report figures and page references for all 24 technical checks. ",
         "Video timestamps remain pending because the final four-to-six-minute demo video was not available for timestamping. ",
         "Links are repository-relative. Status vocabulary: VERIFIED, SUPPORTED BY STORED EVIDENCE, PARTIAL, FAILED, UNVERIFIED.", "",
         "| ID | Acceptance check (abridged) | Source | Test / verification | Actual result | Evidence artifact | Screenshot | Doc page | Video | Status |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for rid in ids:
    a = A[rid]; b = B[rid]
    # b columns: ID, Actual, Evidence, Figure/page, Video, Status
    actual = b[1]; evidence = b[2]; figpage = b[3]; status = b[5]
    # resolve figure key from raw cell
    m = re.search(r"\[\[FIGNUM:([^\]]+)\]\]", figpage)
    fig_link = "—"
    if m:
        key = m.group(1)
        fp = bd.FIG_DATA[key]["path"]
        fig_link = f"[Figure {bd.FIG_NUM[key]}](docs/final/{fp})"
    page_cell = bd.replace_tokens(figpage, page_map, fig_pages, tab_pages)
    page_cell = re.sub(r"\[\]|\[\[[^\]]+\]\]", "", page_cell).strip()
    # only retain page part after slash if figure number present
    pmatch = re.search(r"p\.\s*(\d+)", page_cell)
    page = pmatch.group(1) if pmatch else "—"
    actual = bd.replace_tokens(actual, page_map, fig_pages, tab_pages)
    evidence = bd.replace_tokens(evidence, page_map, fig_pages, tab_pages)
    src = bd.replace_tokens(a[2], page_map, fig_pages, tab_pages)
    test = bd.replace_tokens(a[3], page_map, fig_pages, tab_pages)
    lines.append(f"| {rid} | {a[1]} | {src} | {test} | {actual} | {evidence} | {fig_link} | {page} | Pending | {status} |")
lines += ["", "## Reproduction commands", "",
          "```powershell",
          ".\.venv\Scripts\python.exe -m pytest tests astra_gui/tests phase2/tests -q",
          ".\.venv\Scripts\python.exe scripts\audit_r5_accessibility.py",
          ".\.venv\Scripts\python.exe scripts\perf_r5_1msps.py",
          ".\.venv\Scripts\python.exe scripts\generate_gui_test_50.py",
          ".\.venv\Scripts\python.exe scripts\compare_gui_test_results.py --batch docs/exports/batch_50_r2fallback_20261220/batch_summary.json --ground-truth outputs/gui_test_50/ground_truth/ground_truth.json --out outputs/gui_test_50/comparison_r2fallback",
          "```", "",
          "The full suite report at code commit 33a83dc: **91 passed, 0 failed, 0 skipped** (20m09s, 27 warnings). The final tag 6abe55b adds one R5 test; **92 tests are collected** and the added R5 test passed (9 R5 tests). A complete 92-test rerun was not completed before this report. ",
          "Phase-2 production statement coverage: **75.18%**; GUI source: **27.77%** (reported separately). ",
          "Independent R2 artifact: 324 signal captures plus 18 OOD controls; Top-48 CRC 148/162 = 91.36% at SNR ≥12 dB; 0 false positives. ",
          "R3 50-signal blind GUI fallback: 16/50 → 42/50; all 42 payloads exact; 0 false positives. ",
          "R1 reference: 22 bursts detected/triaged; max capture-completion-to-triage 2,433.75 ms; 3 recorded OTA + 3 live remote KiwiSDR streams.", "",
          "## Status counts", ""]
statuses = Counter(bd.replace_tokens(B[rid][5], page_map, fig_pages, tab_pages).strip() for rid in ids)
lines += [f"- **{k}**: {v}" for k, v in sorted(statuses.items())]
lines += ["", "## Standing limitations / missing evidence", "",
          "- R5.1: R1–R4 and login/onboarding are localised; the legacy advanced Workstation canvas remains English.",
          "- R5.2: visual alerts and voice control are implemented; the build host has only en-US SAPI voices, so native Telugu/Hindi speech was not heard.",
          "- R5.3: the desktop-equivalent audit is 100/100 (18/18 checks); no official web Lighthouse or Accessibility Scanner score was produced for a native PySide6 UI.",
          "- R3.4: SigMF round-trip uses the project's own writer/reader; a third-party SigMF reader was not installed.",
          "- NFR.4: the Windows one-command start script and health check were exercised; a clean Windows profile, local Docker run and hosted GitHub Actions run were not independently rerun for this report.",
          "- Final 4–6 minute demo video and requirement-level timestamps: pending.",
          "- R2 GUI saved-view legacy 315-capture display is not used for headline numbers; the official 324-capture artifact is used."]
(ROOT / "EVIDENCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---- SCREENSHOT_INDEX.md
sl = ["# HWA26-WM33 | Screenshot and figure index", "",
      f"Generated from the final report source. Figures: {len(bd.FIG_KEYS)}. Report pages: {pages}. "
      "Every figure is embedded in the report; the paths below are repository-relative.", "",
      "| Figure | Title | Requirement | Source / path | Report page |",
      "|---|---|---|---|---:|"]
for key in bd.FIG_KEYS:
    d = bd.FIG_DATA[key]
    path = d["path"]
    if path.startswith("screenshots/"):
        source = "running PySide6 application" if key not in ("r1_waveforms",) else "analysis artifact"
        if key == "r3_frame2":
            source = "running PySide6 application (current frame view)"
        if key == "r5_onboard":
            source = "running PySide6 application (reopened onboarding)"
        if key == "login_te":
            source = "running PySide6 application (Telugu login)"
        if key == "r5_360":
            source = "running PySide6 application at 360 logical px"
    elif path.startswith("diagrams/"):
        source = "generated architecture diagram from the implementation"
        if key == "baseline":
            source = "supplied baseline drawing; reconciled against the implementation in the report"
    elif path.startswith("figures/"):
        source = "generated from measured artifacts / evidence"
    else:
        source = "repository evidence"
    sl.append(f"| Figure {bd.FIG_NUM[key]} | {d['caption']} — {path} | {d['req']} | {source}; `docs/final/{path}` | {fig_pages.get(key, '—')} |")
sl += ["", "## Consolidated evidence targets", "",
       "The brief listed 57 suggested figures. The final report embeds 38 non-duplicative figures; related evidence is combined (for example, R1 preset/alert/queue in one screen; R2 accuracy, recovery, confusion, Top-K, latency and dataset design as separate evidence graphs). No empty figure numbers or placeholder screenshots are used. All interface screenshots are from the actual application; charts are generated from the stored artifacts."]
(ROOT / "SCREENSHOT_INDEX.md").write_text("\n".join(sl) + "\n", encoding="utf-8")

# ---- DOCUMENTATION_SOURCE.md
src = (ROOT / ".cache" / "doc_part1.md").read_text(encoding="utf-8")
header = """# ASTRA — HWA26-WM33 documentation source

This is the controlled Markdown source used to generate `HWA26-WM33_docs.docx` and `HWA26-WM33_docs.pdf`. It contains figure/table directives, page-reference tokens and evidence references. The renderer is `scripts/build_final_docs.py`; the page-number maps are in `.cache/page_map.json`. Do not edit the generated PDF directly when a substantive correction is needed.

"""
(ROOT / "DOCUMENTATION_SOURCE.md").write_text(header + src + "\n", encoding="utf-8")

# ---- DOCUMENTATION_AUDIT.md
fig_kinds = Counter()
for key, d in bd.FIG_DATA.items():
    p = d["path"]
    if p.startswith("diagrams/"): fig_kinds["diagrams"] += 1
    elif key == "r1_waveforms": fig_kinds["waveform evidence figures"] += 1
    elif p.startswith("figures/"): fig_kinds["graphs"] += 1
    else: fig_kinds["application screenshots"] += 1
screenshot_keys = [k for k, d in bd.FIG_DATA.items() if d["path"].startswith("screenshots/")]
al = ["# HWA26-WM33 | Final documentation audit", "",
      "This audit describes the generated documentation package and its verification status. It is intentionally conservative: unresolved external, host-specific or out-of-scope checks are listed as limitations, not hidden.", "",
      "## Package", "",
      f"- PDF: `HWA26-WM33_docs.pdf` — **{pages} pages**, A4 portrait, embedded Nirmala UI (Telugu/Hindi) and Segoe UI / Consolas fonts.",
      "- DOCX: `HWA26-WM33_docs.docx` — editable source, A4, same figure/table content.",
      f"- Figures: **{len(bd.FIG_KEYS)}** — {fig_kinds.get('application screenshots',0)} application screenshots, {fig_kinds.get('graphs',0)} quantitative graphs, {fig_kinds.get('diagrams',0)} diagrams, {fig_kinds.get('waveform evidence figures',0)} waveform-evidence figure.",
      f"- Tables: **{len(bd.TAB_KEYS)}**.",
      f"- Report pages: **{pages}** (the brief recommends approximately 40–60 pages; the final document is one page over that approximate range).",
      "- PDF bookmarks: heading outline available; clickable TOC entries use internal bookmarks and are verified by annotations.",
      "- Source: `DOCUMENTATION_SOURCE.md`; evidence index: `EVIDENCE.md`; figure index: `SCREENSHOT_INDEX.md`.", "",
      "## Requirement coverage", ""]
for k, v in sorted(statuses.items()):
    al.append(f"- **{k}**: {v} of 24")
al += ["",
       "All 24 technical checks are addressed. **20 are VERIFIED**, **3 are SUPPORTED BY STORED EVIDENCE** (R3.4 external-reader gap, R5.2 native-voice host gap, R5.3 internal-only accessibility audit), and **1 is PARTIAL** (R5.1 legacy Workstation localisation). No requirement is marked UNVERIFIED or FAILED. The status definitions are in the report and EVIDENCE.md.", "",
       "## Verification evidence", "",
       "- Release suite at code commit 33a83dc: **91 passed**, 0 failed, 0 skipped, 27 warnings; runtime 20m09s. Final tag 6abe55b collects **92 tests**; the added R5 test passed separately; a full 92-test rerun was not completed.",
       "- Phase-2 production coverage: **75.18%** (5,351 statements; tests excluded), exceeding the 60% NFR target; GUI source 27.77% is reported separately.",
       "- Performance: 1,000,000 complex samples at 1 MS/s, CPU, **22.69 s**, CRC_PASS; earlier local run 19.69 s.",
       "- R1: 3 recorded OTA + 3 live remote KiwiSDR streams, 22 bursts, 22/22 triaged, max 2,433.75 ms.",
       "- R2: 324 signal + 18 OOD, seed 20261219; fusion 93.06% ≥10 dB; Top-48 148/162 = 91.36% ≥12 dB; Top-1 29/162 = 17.90%; +73.46 pp; 0 false positives.",
       "- R3: verified `cap_0001` report/frame; 50 OTA slices processed with 0 errors and 0 frames; 50-signal blind GUI batch 16→42 CRC passes after fallback, 42/42 exact, 0 false positives.",
       "- R4: bcrypt/JWT, 403/422/429 and audit exercised through the real FastAPI app; admin audit view captured.",
       "- R5: language switch and onboarding verified; desktop audit 18/18 checks, 100/100, 0 critical at 360 px; native te/hi TTS not available on host.", "",
       "## Missing or deferred evidence", "",
       "- Official Lighthouse/Accessibility Scanner report for the native desktop UI (Lighthouse is a web tool; the custom audit is the substitute).",
       "- Native Telugu/Hindi speech output (host has only en-US SAPI voices).",
       "- Third-party SigMF reader/reopen verification.",
       "- Clean-profile installer run and local Docker / hosted GitHub Actions run.",
       "- Final 4–6 minute demo video and requirement-level timestamps.",
       "- Legacy Workstation screen localisation.",
       "- R5.1 completion (legacy Workstation) and R5.2/R5.3 external confirmation.", "",
       "## Broken links / source checks", "",
       "- All report source paths are repository-relative; no personal absolute path is used in the report.",
       "- `EVIDENCE.md` and `SCREENSHOT_INDEX.md` are generated from the same figure/table registry as the report. Links inside the report use artifact paths under `docs/`, `outputs/`, `verification/` and `astra_*`/`phase2/`.",
       "- The final PDF was scanned for personal tokens (`srira`, `C:\\Users`, team/college identifiers) and none were found in text; screenshots were captured from the application window without taskbar or personal desktop context.",
       "- The current R2 official artifact is used for all headline numbers; the older 315-capture saved GUI view is not used for headline claims.", "",
       "## Anonymity and metadata", "",
       "- Official team code only: **HWA26-WM33**.",
       "- PDF/DOCX title, author, subject and keywords use the team code. No individual author, email, team name, institution, member name or personal account is included.",
       "- No passwords, JWT tokens, environment values, private keys or personal desktop content are included.",
       "- Repository URL/owner identifiers are not displayed in the report; paths are repository-relative.", "",
       "## Remaining submission risks", "",
       "1. **R5.1 is partial** because the legacy Workstation canvas is English-only; the reference R1–R4 screens and login are localised. This is the largest requirement gap.",
       "2. **R5.2/R5.3 external confirmation** is not available on this host; the report states the internal audit and voice fallback rather than claiming a native-voice or third-party score.",
       "3. **R3.4 external reader** is not installed; the internal SigMF round-trip is verified but not a second implementation.",
       "4. **NFR.4 clean-profile and Docker/CI** were not independently executed; the local Windows start script and health preflight passed.",
       "5. **Final video/timestamps** are pending. The report leaves them explicitly pending rather than inventing times.",
       "6. **R2 fallback module coverage** is low (10% in the late release run); additional tests are recommended before production hardening.", "",
       "## Page/figure/table verification", "",
       f"- All {pages} pages rendered successfully through LibreOffice; selected representative pages (cover, document control, TOC, lists, architecture, R1, R2, R3, R4, R5, NFR, traceability matrix, glossary) were visually inspected at 100–200 dpi. Programmatic checks cover page count, TOC annotations, bookmarks, embedded fonts and metadata.",
       "- Page/table references in the final PDF were generated by a PDF-outline and caption pass; the page map is stored in `.cache/page_map.json`.",
       "- The report page count in the footer should be checked once more after any final regeneration; this audit should be read with the footer count in the delivered PDF."]
# use actual current page count, not ambiguous text
al = [x.replace("60 pages before the final page-number pass, 61 previously; verify current page count in the footer", f"{pages} pages")
      for x in al]
al = [x.replace("All 61?/60 pages were rendered", f"All {pages} pages were generated") for x in al]
(ROOT / "DOCUMENTATION_AUDIT.md").write_text("\n".join(al) + "\n", encoding="utf-8")

# ---- copies of results into docs/final (for the evidence package)
import shutil
(ROOT / "docs" / "final" / "test_results").mkdir(parents=True, exist_ok=True)
for srcp, dstp in [
    ("verification/release_coverage.json", "docs/final/test_results/release_coverage.json"),
    (".cache/release_tests_coverage.log", "docs/final/test_results/test_suite_release.log"),
    ("verification/run_20261220_113623/cpu_performance.txt", "docs/final/test_results/cpu_performance.txt"),
    ("docs/r5_demo/accessibility_audit.txt", "docs/final/test_results/accessibility_audit.txt"),
    ("docs/exports/batch_50_r2fallback_20261220/batch_summary.json", "docs/final/benchmark_results/batch_50_r2fallback.json"),
    ("outputs/gui_test_50/comparison_r2fallback/comparison.json", "docs/final/benchmark_results/gui_test_50_comparison.json"),
]:
    if (ROOT / srcp).exists():
        shutil.copy2(ROOT / srcp, ROOT / dstp)
print("wrote EVIDENCE.md, SCREENSHOT_INDEX.md, DOCUMENTATION_SOURCE.md, DOCUMENTATION_AUDIT.md")
print("pages", pages, "figures", len(bd.FIG_KEYS), "tables", len(bd.TAB_KEYS), "statuses", dict(statuses))
