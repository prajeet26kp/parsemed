#!/usr/bin/env python3
"""
Evaluation script for the clinical condition extraction pipeline.

Usage:
    python evaluate.py \
        --output-dir ./output/train \
        --labels-dir ./train/labels \
        --patients ./train_patients.json \
        [--verbose] \
        [--per-patient]

Scores:
    1. Condition F1    — precision/recall on matched conditions
    2. Status accuracy — for matched conditions, fraction with correct status
    3. Onset accuracy  — for matched conditions, fraction with correct onset
    4. Evidence F1     — span-level precision/recall within matched conditions
"""

import argparse
import json
import math
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ABBREV_EXPANSIONS = {
    r"\bards\b": "acute respiratory distress syndrome",
    r"\bcad\b": "coronary artery disease",
    r"\bt2dm\b": "type 2 diabetes mellitus",
    r"\bdm\b": "diabetes mellitus",
    r"\bchf\b": "congestive heart failure",
    r"\bcopd\b": "chronic obstructive pulmonary disease",
    r"\baf\b|\bafib\b": "atrial fibrillation",
    r"\bhtn\b": "hypertension",
    r"\bcva\b": "cerebrovascular accident",
    r"\buti\b": "urinary tract infection",
    r"\bcll\b": "chronic lymphocytic leukemia",
    r"\baml\b": "acute myeloid leukemia",
    r"\btbi\b": "traumatic brain injury",
    r"\bdvt\b": "deep vein thrombosis",
    r"\bpe\b": "pulmonary embolism",
    r"\bmi\b": "myocardial infarction",
    r"\bniddm\b": "non insulin dependent diabetes mellitus",
}


def normalize_name(name: str) -> str:
    """Lowercase, expand common medical abbreviations, strip punctuation."""
    name = name.lower().strip()
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    for pattern, expansion in _ABBREV_EXPANSIONS.items():
        name = re.sub(pattern, expansion, name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def name_similarity(a: str, b: str) -> float:
    """Token-Jaccard + sequence ratio average."""
    na, nb = normalize_name(a), normalize_name(b)
    # sequence ratio
    seq = SequenceMatcher(None, na, nb).ratio()
    # token jaccard
    ta, tb = set(na.split()), set(nb.split())
    jaccard = len(ta & tb) / len(ta | tb) if ta | tb else 0.0
    return 0.5 * seq + 0.5 * jaccard


# ---------------------------------------------------------------------------
# Date parsing / comparison
# ---------------------------------------------------------------------------

MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def parse_onset(onset) -> tuple[int | None, int | None, int | None]:
    """Return (year, month, day) — any component may be None."""
    if onset is None:
        return (None, None, None)
    s = str(onset).strip()

    # ISO: YYYY-MM-DD or YYYY-MM
    m = re.match(r"(\d{4})-(\d{2})(?:-(\d{2}))?", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), (int(m.group(3)) if m.group(3) else None)
        return (y, mo, d)

    # MM/DD/YYYY or MM/YYYY
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        return (int(m.group(3)), int(m.group(1)), int(m.group(2)))
    m = re.match(r"(\d{1,2})/(\d{4})", s)
    if m:
        return (int(m.group(2)), int(m.group(1)), None)

    # "March 2021", "16 March 2021", "March 16 2021"
    m = re.search(r"(\d{1,2})\s+([a-zA-Z]+)\s+(\d{4})", s)
    if m:
        mo_str = m.group(2).lower()
        mo = MONTH_MAP.get(mo_str)
        return (int(m.group(3)), mo, int(m.group(1))) if mo else (None, None, None)
    m = re.search(r"([a-zA-Z]+)\s+(\d{1,2})[,\s]+(\d{4})", s)
    if m:
        mo_str = m.group(1).lower()
        mo = MONTH_MAP.get(mo_str)
        return (int(m.group(3)), mo, int(m.group(2))) if mo else (None, None, None)
    m = re.search(r"([a-zA-Z]+)\s+(\d{4})", s)
    if m:
        mo_str = m.group(1).lower()
        mo = MONTH_MAP.get(mo_str)
        return (int(m.group(2)), mo, None) if mo else (None, None, None)

    # Year only
    m = re.match(r"(\d{4})$", s.strip())
    if m:
        return (int(m.group(1)), None, None)

    return (None, None, None)


def onset_match(pred_onset, gt_onset, partial_credit: bool = True) -> float:
    """
    Returns a score in [0, 1]:
      1.0  — year + month + day all match (or both None)
      0.75 — year + month match (day unknown in either)
      0.5  — year only matches
      0.0  — year mismatch or both cannot be parsed

    If partial_credit=False, returns 1.0 or 0.0 only.
    """
    py, pm, pd = parse_onset(pred_onset)
    gy, gm, gd = parse_onset(gt_onset)

    if py is None and gy is None:
        return 1.0  # both unknown

    if py is None or gy is None:
        return 0.0  # one known, one not

    if py != gy:
        return 0.0

    if not partial_credit:
        return 1.0  # year matches, that's enough

    # year matches
    if pm is None or gm is None:
        return 0.5  # only year-level comparison possible
    if pm != gm:
        return 0.5  # year right, month wrong → partial

    # month matches
    if pd is None or gd is None:
        return 0.75
    return 1.0 if pd == gd else 0.75


# ---------------------------------------------------------------------------
# Condition matching (bipartite greedy)
# ---------------------------------------------------------------------------

# Three-tier matching gates to prevent garbage matches while allowing abbreviation/synonym matches:
#   same cat+subcat:           name_sim >= 0.18  (low — abbreviations like "ARDS" count)
#   same category, diff subcat: name_sim >= 0.38  (medium — must share main concept)
#   different category:         name_sim >= 0.55  (high — name must dominate)
SAME_SUBCAT_MIN_SIM = 0.18
SAME_CAT_MIN_SIM    = 0.38
CROSS_CAT_MIN_SIM   = 0.55


def match_conditions(pred_list: list[dict], gt_list: list[dict]) -> list[tuple[dict, dict]]:
    """
    Greedy bipartite matching by (category, subcategory) first, then name similarity.
    Returns list of (pred, gt) matched pairs.
    """
    # Build similarity matrix
    scores = []
    for i, p in enumerate(pred_list):
        for j, g in enumerate(gt_list):
            p_cat = p.get("category", "").lower()
            p_sub = p.get("subcategory", "").lower()
            g_cat = g.get("category", "").lower()
            g_sub = g.get("subcategory", "").lower()

            same_subcat = (p_cat == g_cat) and (p_sub == g_sub)
            same_cat    = (p_cat == g_cat) and not same_subcat

            sim = name_similarity(p.get("condition_name", ""), g.get("condition_name", ""))

            # Gate: must clear per-tier minimum
            if same_subcat and sim < SAME_SUBCAT_MIN_SIM:
                continue
            elif same_cat and sim < SAME_CAT_MIN_SIM:
                continue
            elif not same_subcat and not same_cat and sim < CROSS_CAT_MIN_SIM:
                continue

            # Score: full taxonomy boost only for exact cat+subcat match
            if same_subcat:
                effective = sim + 0.30
            elif same_cat:
                effective = sim + 0.10
            else:
                effective = sim
            scores.append((effective, i, j))

    scores.sort(reverse=True)

    used_pred, used_gt = set(), set()
    pairs = []
    for score, i, j in scores:
        if i in used_pred or j in used_gt:
            continue
        if score < 0.35:
            break
        pairs.append((pred_list[i], gt_list[j]))
        used_pred.add(i)
        used_gt.add(j)

    return pairs


# ---------------------------------------------------------------------------
# Evidence scoring
# ---------------------------------------------------------------------------

def span_overlap(span_a: str, span_b: str) -> float:
    """Normalized character-level overlap (Jaccard on character n-grams is too slow;
    use token Jaccard on lowercased words instead)."""
    ta = set(normalize_name(span_a).split())
    tb = set(normalize_name(span_b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def score_evidence(pred_evidence: list[dict], gt_evidence: list[dict],
                   overlap_threshold: float = 0.4) -> dict:
    """
    Compute evidence precision, recall, F1.
    A predicted evidence item is a TP if there exists a GT item with:
      - same note_id
      - span overlap >= overlap_threshold
    """
    if not gt_evidence and not pred_evidence:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not gt_evidence:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0}
    if not pred_evidence:
        return {"precision": 1.0, "recall": 0.0, "f1": 0.0}

    gt_matched = set()
    tp_pred = 0

    for pe in pred_evidence:
        for gi, ge in enumerate(gt_evidence):
            if gi in gt_matched:
                continue
            if pe.get("note_id") != ge.get("note_id"):
                continue
            ov = span_overlap(pe.get("span", ""), ge.get("span", ""))
            if ov >= overlap_threshold:
                tp_pred += 1
                gt_matched.add(gi)
                break

    precision = tp_pred / len(pred_evidence) if pred_evidence else 0.0
    recall = len(gt_matched) / len(gt_evidence) if gt_evidence else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------
# Per-patient evaluation
# ---------------------------------------------------------------------------

def evaluate_patient(pred: dict, gt: dict, verbose: bool = False) -> dict:
    pred_conditions = pred.get("conditions", [])
    gt_conditions = gt.get("conditions", [])
    patient_id = gt.get("patient_id", "?")

    pairs = match_conditions(pred_conditions, gt_conditions)

    tp = len(pairs)
    fp = len(pred_conditions) - tp
    fn = len(gt_conditions) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    status_scores, onset_scores, evidence_scores = [], [], []

    for p_cond, g_cond in pairs:
        # Status
        ps = p_cond.get("status", "").lower().strip()
        gs = g_cond.get("status", "").lower().strip()
        status_scores.append(1.0 if ps == gs else 0.0)

        # Onset
        onset_scores.append(onset_match(p_cond.get("onset"), g_cond.get("onset")))

        # Evidence
        ev = score_evidence(p_cond.get("evidence", []), g_cond.get("evidence", []))
        evidence_scores.append(ev["f1"])

        if verbose:
            status_ok = "✓" if ps == gs else "✗"
            onset_val = onset_match(p_cond.get("onset"), g_cond.get("onset"))
            print(
                f"  MATCH  pred={p_cond['condition_name']!r:45s}  gt={g_cond['condition_name']!r:45s}"
                f"  status={status_ok}  onset={onset_val:.2f}  ev_f1={ev['f1']:.2f}"
            )

    if verbose:
        matched_pred = {id(p) for p, _ in pairs}
        matched_gt = {id(g) for _, g in pairs}
        for p in pred_conditions:
            if id(p) not in matched_pred:
                print(f"  FP     pred={p['condition_name']!r}")
        for g in gt_conditions:
            if id(g) not in matched_gt:
                print(f"  FN     gt={g['condition_name']!r}")

    def avg(lst):
        return sum(lst) / len(lst) if lst else float("nan")

    return {
        "patient_id": patient_id,
        "n_pred": len(pred_conditions),
        "n_gt": len(gt_conditions),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "condition_precision": precision,
        "condition_recall": recall,
        "condition_f1": f1,
        "status_accuracy": avg(status_scores),
        "onset_accuracy": avg(onset_scores),
        "evidence_f1": avg(evidence_scores),
    }


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

def aggregate(results: list[dict]) -> dict:
    """Macro-average across patients (skip NaN)."""
    keys = [
        "condition_precision", "condition_recall", "condition_f1",
        "status_accuracy", "onset_accuracy", "evidence_f1",
    ]

    def macro_avg(key):
        vals = [r[key] for r in results if not math.isnan(r[key])]
        return sum(vals) / len(vals) if vals else float("nan")

    # Also compute micro F1 for conditions
    total_tp = sum(r["tp"] for r in results)
    total_fp = sum(r["fp"] for r in results)
    total_fn = sum(r["fn"] for r in results)
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    agg = {k: macro_avg(k) for k in keys}
    agg.update({
        "micro_condition_precision": micro_p,
        "micro_condition_recall": micro_r,
        "micro_condition_f1": micro_f1,
    })
    return agg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate clinical condition extraction outputs.")
    parser.add_argument("--output-dir", required=True, help="Directory with predicted patient_XX.json files")
    parser.add_argument("--labels-dir", required=True, help="Directory with ground-truth patient_XX.json files")
    parser.add_argument("--patients", help="JSON file listing patient IDs to evaluate (optional; defaults to all labels found)")
    parser.add_argument("--verbose", action="store_true", help="Print per-condition match details")
    parser.add_argument("--per-patient", action="store_true", help="Print per-patient score table")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    labels_dir = Path(args.labels_dir)

    # Determine patient list
    if args.patients:
        with open(args.patients) as f:
            patient_ids = json.load(f)
    else:
        patient_ids = [p.stem for p in sorted(labels_dir.glob("patient_*.json"))]

    if not patient_ids:
        print("No patients found. Check --patients or --labels-dir.", file=sys.stderr)
        sys.exit(1)

    results = []
    missing = []

    for pid in patient_ids:
        gt_path = labels_dir / f"{pid}.json"
        pred_path = output_dir / f"{pid}.json"

        if not gt_path.exists():
            print(f"[WARN] No label file for {pid}, skipping.", file=sys.stderr)
            continue
        if not pred_path.exists():
            print(f"[WARN] No prediction file for {pid}, treating as empty.", file=sys.stderr)
            missing.append(pid)
            with open(gt_path) as f:
                gt = json.load(f)
            pred = {"patient_id": pid, "conditions": []}
        else:
            with open(gt_path) as f:
                gt = json.load(f)
            with open(pred_path) as f:
                pred = json.load(f)

        if args.verbose:
            print(f"\n{'='*80}")
            print(f"Patient: {pid}  (pred={len(pred.get('conditions',[]))}  gt={len(gt.get('conditions',[]))})")
        result = evaluate_patient(pred, gt, verbose=args.verbose)
        results.append(result)

    if not results:
        print("No results to aggregate.", file=sys.stderr)
        sys.exit(1)

    # Per-patient table
    if args.per_patient or args.verbose:
        header = f"{'Patient':<14} {'GT':>4} {'Pred':>4} {'TP':>3} {'FP':>3} {'FN':>3}  {'Cond-F1':>8}  {'Status':>7}  {'Onset':>7}  {'Ev-F1':>7}"
        print(f"\n{header}")
        print("-" * len(header))
        for r in results:
            def fmt(v):
                return f"{v:.3f}" if not math.isnan(v) else "  n/a"
            print(
                f"{r['patient_id']:<14} {r['n_gt']:>4} {r['n_pred']:>4} "
                f"{r['tp']:>3} {r['fp']:>3} {r['fn']:>3}  "
                f"{fmt(r['condition_f1']):>8}  "
                f"{fmt(r['status_accuracy']):>7}  "
                f"{fmt(r['onset_accuracy']):>7}  "
                f"{fmt(r['evidence_f1']):>7}"
            )

    agg = aggregate(results)

    print(f"\n{'='*50}")
    print(f"AGGREGATE SCORES  ({len(results)} patient(s))")
    print(f"{'='*50}")
    print(f"  Condition  precision  : {agg['condition_precision']:.3f}  (macro)")
    print(f"  Condition  recall     : {agg['condition_recall']:.3f}  (macro)")
    print(f"  Condition  F1         : {agg['condition_f1']:.3f}  (macro)")
    print(f"  Condition  F1 (micro) : {agg['micro_condition_f1']:.3f}")
    print(f"  Status     accuracy   : {agg['status_accuracy']:.3f}  (over matched pairs)")
    print(f"  Onset      accuracy   : {agg['onset_accuracy']:.3f}  (partial-credit, over matched pairs)")
    print(f"  Evidence   F1         : {agg['evidence_f1']:.3f}  (over matched pairs)")

    if missing:
        print(f"\n  Missing predictions: {', '.join(missing)}")

    # Return non-zero exit if condition F1 is very low
    if agg["micro_condition_f1"] < 0.01 and len(results) > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
