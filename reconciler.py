"""
reconciler.py
-------------
Global reconciliation: deduplication + temporal reduction.

Architecture (C): Temporal reduction
  status = reduce(mentions, key=note_order, fn=last_occurrence)
  onset  = reduce(mentions, key=note_order, fn=first_valid_stated_date)

Two-stage:
  1. Rule-based pre-grouping (fast, cheap — catches obvious duplicates)
  2. LLM reconciliation (handles semantic coreference, e.g. "DM" == "T2DM")
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .extractor import ConditionMention, PatientState, HISTORY_SECTIONS
from .llm import call_llm, parse_json_response
from .prompts import build_taxonomy_summary, reconciliation_prompt


# ── Date parsing utilities ──────────────────────────────────────────────────

MONTH_MAP = {
    "january": "January", "february": "February", "march": "March",
    "april": "April", "may": "May", "june": "June", "july": "July",
    "august": "August", "september": "September", "october": "October",
    "november": "November", "december": "December",
    "jan": "January", "feb": "February", "mar": "March", "apr": "April",
    "jun": "June", "jul": "July", "aug": "August", "sep": "September",
    "oct": "October", "nov": "November", "dec": "December",
}

_FULL_DATE = re.compile(
    r"(\d{1,2})\s+(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+(\d{4})", re.IGNORECASE
)
_MONTH_YEAR = re.compile(
    r"(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+(\d{4})", re.IGNORECASE
)
_NUMERIC_DATE = re.compile(r"(\d{1,2})[\/\-](\d{1,2})[\/\-](\d{4})")
_YEAR_ONLY = re.compile(r"\b(19|20)\d{2}\b")


def date_specificity(date_str: Optional[str]) -> int:
    """
    Returns specificity score for sorting:
      full date (day+month+year) → 3
      month+year                 → 2
      year only                  → 1
      null                       → 0
    """
    if not date_str:
        return 0
    if _FULL_DATE.search(date_str):
        return 3
    if _MONTH_YEAR.search(date_str):
        return 2
    if _NUMERIC_DATE.search(date_str):
        return 2
    if _YEAR_ONLY.search(date_str):
        return 1
    return 0


def pick_best_onset(dates: List[Tuple[Optional[str], int]]) -> Optional[str]:
    """
    Temporal reduction for onset:
      - Prefer explicitly stated dates (onset_hint) over encounter dates
      - Among stated dates, prefer earliest
      - Among ties in specificity, prefer more specific format

    Args:
        dates: list of (date_string, source_priority)
               source_priority: 2=onset_hint stated, 1=encounter_date fallback
    """
    # Filter nulls
    valid = [(d, p) for d, p in dates if d]
    if not valid:
        return None

    # Prefer stated dates
    stated = [(d, p) for d, p in valid if p == 2]
    candidates = stated if stated else valid

    # Sort by specificity descending, then take most specific
    candidates.sort(key=lambda x: date_specificity(x[0]), reverse=True)

    # Among equally specific, take the "earliest" — heuristic: shorter year = earlier
    # For full comparison we'd need proper date parsing; this is a reasonable approximation
    best_spec = date_specificity(candidates[0][0])
    same_spec = [d for d, _ in candidates if date_specificity(d) == best_spec]

    # Try to find earliest by year
    def extract_year(s: str) -> int:
        m = _YEAR_ONLY.search(s)
        return int(m.group()) if m else 9999

    same_spec.sort(key=extract_year)
    return same_spec[0]


# ── Status state machine ────────────────────────────────────────────────────

STATUS_PRIORITY = {"active": 2, "suspected": 1, "resolved": 0}

def reduce_status(statuses: List[str]) -> str:
    """
    Temporal reduction for status: use the last occurrence.
    But handle recurrence: resolved → active = recurrence → use active.
    
    This implements the FSM:
      suspected → active → resolved
      resolved → active  (recurrence)
    """
    if not statuses:
        return "active"

    # Last status wins (temporal reduction)
    last = statuses[-1]

    # Check for recurrence pattern: resolved appears, then active appears after
    resolved_idx = None
    for i, s in enumerate(statuses):
        if s == "resolved":
            resolved_idx = i

    if resolved_idx is not None:
        after_resolved = statuses[resolved_idx + 1:]
        if any(s in ("active", "suspected") for s in after_resolved):
            return "active"

    return last


# ── Rule-based pre-grouping ─────────────────────────────────────────────────

def normalize_name(name: str) -> str:
    """Normalize condition name for fuzzy matching."""
    name = name.lower().strip()
    # Common abbreviation expansions
    expansions = {
        r"\bt2dm\b": "type 2 diabetes mellitus",
        r"\bdm\b": "diabetes mellitus",
        r"\bchf\b": "congestive heart failure",
        r"\bcopd\b": "chronic obstructive pulmonary disease",
        r"\bcad\b": "coronary artery disease",
        r"\baf\b|\baafib\b|\bafib\b": "atrial fibrillation",
        r"\bhtn\b": "hypertension",
        r"\bcva\b": "cerebrovascular accident",
        r"\buti\b": "urinary tract infection",
        r"\bcll\b": "chronic lymphocytic leukemia",
        r"\bcml\b": "chronic myelogenous leukemia",
        r"\ball\b": "acute lymphoblastic leukemia",
        r"\baml\b": "acute myeloid leukemia",
        r"\bnsclc\b": "non-small cell lung cancer",
        r"\bsclc\b": "small cell lung cancer",
    }
    for pattern, expansion in expansions.items():
        name = re.sub(pattern, expansion, name)

    # Strip common modifiers for matching (keep for display)
    name = re.sub(r"\b(mild|moderate|severe|chronic|acute|bilateral|unilateral)\b", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def group_by_taxonomy(mentions: List[ConditionMention]) -> Dict[str, List[ConditionMention]]:
    """
    Pre-group mentions by category.subcategory — conditions in different
    taxonomy buckets cannot be the same condition.
    """
    groups = defaultdict(list)
    for m in mentions:
        key = f"{m.category}.{m.subcategory}"
        groups[key].append(m)
    return dict(groups)


# ── Main Reconciler ─────────────────────────────────────────────────────────

class Reconciler:
    def __init__(
        self,
        llm_config: Dict[str, Any],
        taxonomy: Dict,
        confidence_threshold: float = 0.6,
        ensemble: bool = False,
        verbose: bool = False,
        debug: bool = False,
    ):
        self.llm_config = llm_config
        self.taxonomy = taxonomy
        self.taxonomy_summary = build_taxonomy_summary(taxonomy)
        self.confidence_threshold = confidence_threshold
        self.ensemble = ensemble
        self.verbose = verbose
        self.debug = debug

    def _prepare_mentions_for_llm(self, state: PatientState) -> List[Dict]:
        """Serialize all ConditionMentions into LLM-friendly dicts."""
        result = []
        for m in state.all_mentions:
            result.append({
                "note_id": m.note_id,
                "encounter_date": m.encounter_date,
                "condition_name": m.condition_name,
                "category": m.category,
                "subcategory": m.subcategory,
                "status": m.status,
                "onset_hint": m.onset_hint,
                "confidence": round(m.confidence, 2),
                "evidence": m.evidence,
            })
        return result

    def _rule_based_reduction(
        self, mentions: List[ConditionMention], patient_dob: Optional[str] = None
    ) -> List[Dict]:
        """
        Fast rule-based grouping + temporal reduction.
        Groups by normalized name within same taxonomy bucket.
        This is the cheap first pass before LLM reconciliation.
        """
        groups: Dict[str, List[ConditionMention]] = defaultdict(list)
        for m in mentions:
            key = f"{m.category}.{m.subcategory}::{normalize_name(m.condition_name)}"
            groups[key].append(m)

        results = []
        for key, group in groups.items():
            # Sort by note_id (chronological — text_0 < text_1 < ...)
            group.sort(key=lambda x: x.note_id)

            # Temporal reduction: status = last, onset = earliest stated
            statuses = [m.status for m in group]
            final_status = reduce_status(statuses)

            onset_candidates = []
            history_fallbacks = []  # encounter dates from Medical History mentions only
            for m in group:
                if m.onset_hint and m.onset_hint != patient_dob:
                    onset_candidates.append((m.onset_hint, 2))  # explicitly stated date
                elif m.encounter_date:
                    is_history = (
                        m.source_section is not None
                        and any(h in m.source_section for h in HISTORY_SECTIONS)
                    )
                    if is_history:
                        # Medical History mention: condition pre-existed this note.
                        # Don't use this encounter_date as onset — it's too early.
                        history_fallbacks.append((m.encounter_date, 1))
                    else:
                        # Active/Diagnoses/unknown section: this is a real new finding.
                        onset_candidates.append((m.encounter_date, 1))

            # Only fall back to history encounter dates if nothing better exists
            if not onset_candidates:
                onset_candidates = history_fallbacks

            final_onset = pick_best_onset(onset_candidates)

            # Aggregate all evidence
            all_evidence = []
            seen_spans = set()
            for m in group:
                for e in m.evidence:
                    span = e.get("span", "")
                    if span and span not in seen_spans:
                        all_evidence.append(e)
                        seen_spans.add(span)

            # Use most specific condition name (from highest-confidence mention)
            best_mention = max(group, key=lambda x: x.confidence)

            results.append({
                "condition_name": best_mention.condition_name,
                "category": best_mention.category,
                "subcategory": best_mention.subcategory,
                "status": final_status,
                "onset": final_onset,
                "evidence": all_evidence,
                "_group_key": key,
                "_mention_count": len(group),
            })

        return results

    def reconcile(self, state: PatientState, patient_id: str) -> List[Dict]:
        """
        Full reconciliation pipeline:
          1. Rule-based pre-grouping (fast, handles exact/normalized duplicates)
          2. LLM reconciliation (handles semantic coreference)
          3. Output formatting
        """
        if not state.all_mentions:
            return []

        if self.verbose:
            print(f"\n  Reconciling {len(state.all_mentions)} mentions "
                  f"from {len(set(m.note_id for m in state.all_mentions))} notes")

        # Step 1: Rule-based reduction
        rule_reduced = self._rule_based_reduction(state.all_mentions, patient_dob=state.patient_dob)

        if self.verbose:
            print(f"  After rule-based reduction: {len(rule_reduced)} candidate conditions")

        # Step 2: LLM reconciliation for remaining semantic coreference
        all_mentions_serialized = self._prepare_mentions_for_llm(state)

        print(
            f"  [reconcile] {len(rule_reduced)} candidate conditions"
            f" → LLM deduplication for {patient_id}",
            flush=True,
        )

        messages = reconciliation_prompt(
            patient_id=patient_id,
            all_mentions=all_mentions_serialized,
            taxonomy_summary=self.taxonomy_summary,
            patient_dob=state.patient_dob,
        )

        raw = call_llm(
            self.llm_config, messages, response_format="json",
            label=f"reconcile {patient_id}",
            max_output_tokens=16384, debug=self.debug,
        )
        parsed = parse_json_response(raw)
        llm_conditions = parsed.get("conditions", [])

        if self.verbose:
            print(f"  After LLM reconciliation: {len(llm_conditions)} final conditions")

        # Step 3: Apply rule-based onset/status as safety net
        # If LLM missed something obvious from rules, fall back to rule result
        final = self._merge_rule_and_llm(rule_reduced, llm_conditions)

        return final

    def _find_matching_rule_conditions(
        self,
        lc: Dict,
        rule_index: Dict[str, Dict],
        rule_conditions: List[Dict],
    ) -> List[Dict]:
        """
        Find all rule-based conditions that likely correspond to this LLM condition.
        Primary: exact (cat.subcat::normalized_name) key match.
        Fallback: same cat.subcat + token overlap >= 0.3.
        Returns list (may be >1 if LLM merged several rule groups).
        """
        exact_key = (
            f"{lc.get('category','')}.{lc.get('subcategory','')}"
            f"::{normalize_name(lc.get('condition_name',''))}"
        )
        if exact_key in rule_index:
            return [rule_index[exact_key]]

        # Fuzzy fallback: same taxonomy bucket + name overlap
        lc_tokens = set(normalize_name(lc.get("condition_name", "")).split())
        matches = []
        for rc in rule_conditions:
            if (rc["category"] != lc.get("category") or
                    rc["subcategory"] != lc.get("subcategory")):
                continue
            rc_tokens = set(normalize_name(rc["condition_name"]).split())
            if not lc_tokens or not rc_tokens:
                continue
            overlap = len(lc_tokens & rc_tokens) / len(lc_tokens | rc_tokens)
            if overlap >= 0.3:
                matches.append(rc)
        return matches

    def _merge_rule_and_llm(
        self,
        rule_conditions: List[Dict],
        llm_conditions: List[Dict],
    ) -> List[Dict]:
        """
        Safety merge: prefer LLM output but fill gaps from rule-based results.
        - Onset: prefer more specific date between LLM and rule-based
        - Evidence: UNION all spans from matched rule-based conditions into LLM output
          (the rule-based reduction aggregates spans from every note deterministically;
           the LLM may drop some — force-merging guarantees comprehensive coverage)
        """
        # Index rule conditions by normalized name + taxonomy
        rule_index = {}
        for rc in rule_conditions:
            key = f"{rc['category']}.{rc['subcategory']}::{normalize_name(rc['condition_name'])}"
            rule_index[key] = rc

        final = []
        for lc in llm_conditions:
            matching_rules = self._find_matching_rule_conditions(lc, rule_index, rule_conditions)

            # Onset: trust rule-based result — it is section-aware (skips Medical History
            # encounter dates) and deterministic. LLM onset is a fallback only when
            # rule-based couldn't determine one (i.e. rule onset is null).
            rule_onset = None
            for rc in matching_rules:
                candidate = rc.get("onset")
                if candidate and (
                    rule_onset is None
                    or date_specificity(candidate) > date_specificity(rule_onset)
                ):
                    rule_onset = candidate
            onset = rule_onset if rule_onset else lc.get("onset")

            # Validate status
            status = lc.get("status", "active")
            if status not in ("active", "resolved", "suspected"):
                status = "active"

            # Union evidence: start with LLM evidence, add any rule-based spans not already present
            llm_evidence = lc.get("evidence", [])
            seen_spans = {e.get("span", "") for e in llm_evidence}
            merged_evidence = list(llm_evidence)
            for rc in matching_rules:
                for e in rc.get("evidence", []):
                    span = e.get("span", "")
                    if span and span not in seen_spans:
                        merged_evidence.append(e)
                        seen_spans.add(span)

            # Drop junk evidence items: empty span or line_no=0 (LLM placeholder entries)
            merged_evidence = [
                e for e in merged_evidence
                if e.get("span", "").strip() and e.get("line_no", 0) > 0
            ]

            # Sort evidence by note_id then line_no for clean output
            merged_evidence.sort(key=lambda e: (e.get("note_id", ""), e.get("line_no", 0)))

            final.append({
                "condition_name": lc.get("condition_name", ""),
                "category": lc.get("category", ""),
                "subcategory": lc.get("subcategory", ""),
                "status": status,
                "onset": onset,
                "evidence": merged_evidence,
            })

        return final
