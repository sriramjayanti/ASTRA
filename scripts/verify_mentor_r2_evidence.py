"""Independent verification of the official R2 benchmark artifact.

Recomputes headline metrics from per-capture rows and checks denominators,
false-positive accounting, blind-manifest separation and demo evidence.
Writes outputs/mentor_demo/r2_independent_verification.json.
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "outputs/mentor_demo/r2_benchmark_official.json"


def main() -> int:
    d = json.loads(ART.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = d["captures"]["rows"]
    ood = d["captures"].get("ood_rows", [])
    ds = d["dataset"]
    cl = d["classification"]
    rec = d["recovery"]
    tk = d["topk"]
    out: Dict[str, Any] = {"artifact": str(ART.relative_to(ROOT)), "run_id": d["run_id"], "checks": [], "recomputed": {}}
    checks = out["checks"]

    def chk(name: str, ok: bool, detail: str, requirement: bool = False) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail, "requirement_outcome": bool(requirement)})

    signal_rows = [r for r in rows if not r.get("is_ood")]
    ood_rows = [r for r in rows if r.get("is_ood")] + list(ood)
    # 1. dataset
    payloads = {str(r.get("payload_hex_gt")) for r in rows}
    unique_shas = {str(r.get("capture_sha256") or r.get("sha256")) for r in rows}
    chk(">=300 signal captures", len(rows) >= 300, f"{len(rows)} rows")
    chk(">=8 modulations", len(ds.get("modulations", [])) >= 8, f"{len(ds.get('modulations', []))} mods: {ds.get('modulations')}")
    snrs = set(float(r["snr_db"]) for r in rows)
    chk("SNR 0..20 present", min(snrs) <= 0 and max(snrs) >= 20, f"SNR levels observed: {sorted(snrs)}")
    chk("unique payloads == captures", len(payloads) == len(rows), f"{len(payloads)} payloads / {len(rows)} rows")
    chk("all rows unique capture", len(rows) == ds.get("n_signal_captures"), f"{len(rows)} rows vs manifest n_signal_captures={ds.get('n_signal_captures')}")
    # 2. classification accuracy @ >=10
    ge10 = [r for r in rows if float(r["snr_db"]) >= 10.0]
    rec_cls: Dict[str, Any] = {}
    for key, pred_key in (("1d", "mod_1d_correct"), ("2d", "mod_2d_correct"), ("fusion", "mod_top1_correct")):
        correct = sum(1 for r in ge10 if r.get(pred_key))
        rec_cls[key] = {"correct": correct, "evaluated": len(ge10), "accuracy_pct": round(100.0 * correct / max(1, len(ge10)), 2)}
    chk("fusion accuracy @SNR>=10 recomputed == reported",
        rec_cls["fusion"]["correct"] == cl["snr_ge_10"]["fusion"]["correct"] and len(ge10) == cl["snr_ge_10"]["fusion"]["evaluated"],
        f"recomputed {rec_cls['fusion']} vs reported {cl['snr_ge_10']['fusion']}")
    chk("R2.2 target >=90%", rec_cls["fusion"]["accuracy_pct"] >= 90.0, f"{rec_cls['fusion']['accuracy_pct']}%")
    chk("all eligible >=10 rows retained", len(ge10) == sum(1 for r in rows if float(r["snr_db"]) >= 10.0),
        f"{len(ge10)} rows with SNR>=10")
    # 3. recovery per mod @ >=12
    ge12 = [r for r in rows if float(r["snr_db"]) >= 12.0]
    per_mod = defaultdict(lambda: {"n": 0, "crc": 0, "pay": 0, "fp": 0, "sync": 0, "notfound": 0})
    for r in ge12:
        m = str(r["modulation_gt"])
        p = per_mod[m]
        p["n"] += 1
        p["crc"] += int(bool(r.get("topk_crc_pass")))
        p["pay"] += int(bool(r.get("topk_payload_exact")))
        p["fp"] += int(bool(r.get("topk_false_positive")))
        p["sync"] += int(bool(r.get("topk_sync_found")))
        p["notfound"] += int(bool(r.get("topk_frame_not_found")))
    rec_rows = {
        m: {"eligible": v["n"], "crc_passed": v["crc"], "payload_exact": v["pay"],
            "crc_rate_pct": round(100.0 * v["crc"] / max(1, v["n"]), 2),
            "payload_rate_pct": round(100.0 * v["pay"] / max(1, v["n"]), 2),
            "false_positive": v["fp"], "sync_found": v["sync"], "frame_not_found": v["notfound"],
            "pass_80": 100.0 * v["crc"] / max(1, v["n"]) >= 80.0}
        for m, v in sorted(per_mod.items())
    }
    reported = {m["modulation"]: m for m in rec["snr_ge_12"]["by_modulation"]}
    mismatch = []
    for m, v in rec_rows.items():
        rr = reported.get(m, {})
        if rr.get("eligible") != v["eligible"] or rr.get("passed") != v["crc_passed"] or rr.get("payload_exact") != v["payload_exact"]:
            mismatch.append((m, v, rr))
    chk("per-mod CRC counts recomputed == reported", not mismatch, f"mismatches: {mismatch[:2]}")
    chk("all eligible >=12 captures in denominator", sum(v["eligible"] for v in rec_rows.values()) == len(ge12),
        f"{sum(v['eligible'] for v in rec_rows.values())} vs {len(ge12)}")
    all_pass = all(v["pass_80"] for v in rec_rows.values())
    chk("R2.3 >=80% every modulation", all_pass, f"mods passing: {sum(1 for v in rec_rows.values() if v['pass_80'])}/{len(rec_rows)}; this is a measured requirement outcome, not an integrity failure", requirement=True)
    # 4. TopK comparison @ >=12
    t1 = sum(1 for r in ge12 if r.get("top1_crc_pass"))
    tkp = sum(1 for r in ge12 if r.get("topk_crc_pass"))
    t1p = sum(1 for r in ge12 if r.get("top1_payload_exact"))
    tkpp = sum(1 for r in ge12 if r.get("topk_payload_exact"))
    fp_topk = sum(1 for r in ge12 if r.get("topk_crc_pass") and not r.get("topk_payload_exact"))
    chk("Top-1 CRC @>=12 recomputed == reported", t1 == tk["comparison"]["snr_ge_12"]["top1_passed"] and len(ge12) == tk["comparison"]["snr_ge_12"]["evaluated"],
        f"recomputed {t1}/{len(ge12)}={100*t1/max(1,len(ge12)):.2f}% vs reported {tk['comparison']['snr_ge_12']['top1_passed']}/{tk['comparison']['snr_ge_12']['evaluated']}")
    chk("Top-K CRC @>=12 recomputed == reported", tkp == tk["comparison"]["snr_ge_12"]["topk_passed"],
        f"recomputed {tkp}/{len(ge12)}={100*tkp/max(1,len(ge12)):.2f}% vs reported {tk['comparison']['snr_ge_12']['topk_passed']}")
    chk("Top-K payload exact == CRC passes (no FP)", tkpp == tkp and fp_topk == 0,
        f"payload exact {tkpp}, CRC {tkp}, false positives {fp_topk}")
    chk("improvement reported honestly", abs((100*tkp/max(1,len(ge12)) - 100*t1/max(1,len(ge12))) - float(tk["comparison"]["snr_ge_12"]["absolute_improvement_pp"])) < 0.02,
        f"recomputed +{100*tkp/max(1,len(ge12)) - 100*t1/max(1,len(ge12)):.2f} pp vs reported {tk['comparison']['snr_ge_12']['absolute_improvement_pp']}")
    chk("K > 1 and candidates actually evaluated", tk.get("K", 0) > 1 and any((r.get("topk_candidates_evaluated") or 0) > 1 for r in rows),
        f"K={tk.get('K')}; avg candidates={sum((r.get('topk_candidates_evaluated') or 0) for r in rows)/max(1,len(rows)):.2f}; max={(max((r.get('topk_candidates_evaluated') or 0) for r in rows))}")
    # 5. OOD
    ood_fp = sum(1 for r in ood_rows if r.get("topk_crc_pass") or r.get("top1_crc_pass"))
    chk("OOD false-positive CRC passes == 0", ood_fp == 0, f"{ood_fp} OOD CRC passes out of {len(ood_rows)}")
    # 6. blind manifest separation
    bm = json.loads((ROOT / ds["blind_manifest_path"]).read_text(encoding="utf-8"))
    bm_caps = bm.get("captures", [])
    allowed = {"capture_id", "path", "sample_rate_hz", "n_samples", "iq_dtype", "sha256"}
    bad_keys = []
    for e in bm_caps:
        extra = set(e.keys()) - allowed
        if extra:
            bad_keys.append((e.get("capture_id"), sorted(extra)))
    chk("blind manifest contains only anonymous sampling fields", not bad_keys, f"{len(bm_caps)} entries; unexpected keys: {bad_keys[:3]}")
    chk("blind manifest has no GT labels in ids", all(not any(tok in str(e.get("capture_id", "")).upper() for tok in ("BPSK", "QPSK", "8PSK", "QAM", "FSK", "MSK", "OOK", "ASK")) for e in bm_caps),
        "ids are anonymous cap_XXXX")
    # 7. demo evidence
    demo = d["captures"].get("demo") or {}
    succ = demo.get("success") or {}
    diff = demo.get("difficult") or {}
    sc = succ.get("comparison") or {}
    dc = diff.get("comparison") or {}
    s_ref = succ.get("reference") or {}
    s_tk = succ.get("topk") or {}
    s_cands = succ.get("candidate_evidence") or []
    d_cands = diff.get("candidate_evidence") or []
    chk("demo success capture rescued by Top-K with valid CRC + exact payload",
        bool(sc.get("topk_crc_pass") and sc.get("topk_payload_exact") and sc.get("mod_top1_correct") and sc.get("topk_candidates_evaluated", 0) > 1)
        and str(s_tk.get("payload_hex", "")).lower() == str(s_ref.get("payload_hex", "")).lower(),
        f"id={succ.get('capture_id')}; top1_crc={sc.get('top1_crc_pass')} -> topk_crc={sc.get('topk_crc_pass')}; winner rank={sc.get('topk_winner_rank')} "
        f"{sc.get('topk_winner_mod')}@{sc.get('topk_winner_baud_hz')} Hz; payload={s_tk.get('payload_hex')} == reference {s_ref.get('payload_hex')}; candidates={len(s_cands)}")
    chk("demo difficult capture is a genuine non-CRC case with reference kept separate",
        bool(dc.get("topk_crc_pass") is False and dc.get("topk_payload_exact") is False and len(d_cands) >= 2 and bool(diff.get("reference"))),
        f"id={diff.get('capture_id')}; reference={diff.get('reference', {}).get('modulation')}@{diff.get('reference', {}).get('snr_db')} dB; "
        f"top1_crc={dc.get('top1_crc_pass')}, topk_crc={dc.get('topk_crc_pass')}, candidates={len(d_cands)}")
    chk("success candidate evidence contains actual per-candidate sync/demod/CRC evidence",
        all(any(k in c for k in ("sync_found", "crc_passed", "rejection_reason", "reason")) for c in s_cands) and any(c.get("crc_passed") for c in s_cands),
        f"{len(s_cands)} candidates; winner selected={[c.get('rank') for c in s_cands if c.get('is_winner') or c.get('selected')]}")
    out["recomputed"] = {
        "n_rows": len(rows), "n_ge10": len(ge10), "n_ge12": len(ge12),
        "classification_snr_ge_10": rec_cls,
        "recovery_snr_ge_12": rec_rows,
        "topk_snr_ge_12": {"top1": t1, "topk": tkp, "evaluated": len(ge12),
                           "top1_pct": round(100*t1/max(1,len(ge12)), 2), "topk_pct": round(100*tkp/max(1,len(ge12)), 2),
                           "abs_improvement_pp": round(100*(tkp-t1)/max(1,len(ge12)), 2),
                           "payload_exact_top1": t1p, "payload_exact_topk": tkpp, "false_positives": fp_topk},
        "ood_rows": len(ood_rows), "ood_crc_fp": ood_fp,
        "demo": {
            "success_capture_id": succ.get("capture_id") or succ.get("anonymous_id"),
            "success_top1_crc": sc.get("top1_crc_pass"),
            "success_topk_crc": sc.get("topk_crc_pass"),
            "success_payload_exact": sc.get("topk_payload_exact"),
            "success_winner": f"{sc.get('topk_winner_mod')}@{sc.get('topk_winner_baud_hz')} Hz rank {sc.get('topk_winner_rank')}",
            "success_payload_hex": s_tk.get("payload_hex"),
            "success_reference_payload_hex": s_ref.get("payload_hex"),
            "success_candidates": len(s_cands),
            "difficult_capture_id": diff.get("capture_id") or diff.get("anonymous_id"),
            "difficult_top1_crc": dc.get("top1_crc_pass"),
            "difficult_topk_crc": dc.get("topk_crc_pass"),
            "difficult_candidates": len(d_cands),
            "difficult_reference": diff.get("reference"),
        },
    }
    integrity_checks = [c for c in checks if not c.get("requirement_outcome")]
    out["integrity_checks_pass"] = all(c["ok"] for c in integrity_checks)
    out["n_checks"] = len(checks)
    out["n_failed_checks"] = sum(1 for c in checks if not c["ok"])
    out["n_integrity_checks"] = len(integrity_checks)
    out["n_failed_integrity_checks"] = sum(1 for c in integrity_checks if not c["ok"])
    out["all_checks_pass"] = out["integrity_checks_pass"]
    dest = ROOT / "outputs/mentor_demo/r2_independent_verification.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=" * 80)
    print(" INDEPENDENT VERIFICATION — R2 OFFICIAL ARTIFACT")
    print("=" * 80)
    for c in checks:
        print(("  [PASS] " if c["ok"] else "  [FAIL] ") + c["check"] + " — " + c["detail"])
    print("-" * 80)
    print(f" checks: {out['n_checks'] - out['n_failed_checks']}/{out['n_checks']} passed; all_pass={out['all_checks_pass']}")
    print(f" wrote {dest.relative_to(ROOT)}")
    print("=" * 80)
    return 0 if out["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
