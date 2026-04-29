"""
extractor.py
------------
Local extraction: per-note condition extraction.

Architecture (A): Stateful sequential processing
  state_t+1 = merge(state_t, extract(note_t))

Each note is processed with knowledge of conditions already found in prior notes.
This enables:
  - Coreference across notes (recognizing "DM" as the diabetes already in state)
  - Status update tracking
  - Reduced false positives via prior context
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .llm import call_llm, parse_json_response
from .loader import Note
from .prompts import (
    build_taxonomy_summary,
    local_extraction_prompt,
    verification_prompt,
)

# Section names that indicate high diagnostic confidence
HIGH_CONFIDENCE_SECTIONS = {
    "diagnoses", "primary diagnosis", "diagnosis",
    "discharge diagnoses", "admission diagnoses",
    "final diagnosis", "principal diagnosis",
}

MEDIUM_CONFIDENCE_SECTIONS = {
    "other diagnoses", "secondary diagnoses", "comorbidities",
    "medical history", "past medical history", "pmh",
    "problem list",
}

LOW_CONFIDENCE_SECTIONS = {
    "current presentation", "presenting complaint", "reason for visit",
    "history of present illness", "hpi", "physical examination",
    "recommendations", "plan",
}


@dataclass
class ConditionMention:
    """A single mention of a condition in a specific note."""
    note_id: str
    condition_name: str
    category: str
    subcategory: str
    status: str
    onset_hint: Optional[str]
    confidence: float
    confidence_reason: str
    evidence: List[Dict]  # [{line_no, span}]
    encounter_date: Optional[str] = None
    source_section: Optional[str] = None  # which section this came from


@dataclass
class PatientState:
    """
    Accumulated extraction state across all notes processed so far.
    This is the state_t in: state_t+1 = merge(state_t, extract(note_t))
    """
    patient_id: str
    all_mentions: List[ConditionMention] = field(default_factory=list)
    # condition_name → list of note_ids where it appeared (for coreference hint)
    seen_conditions: Dict[str, List[str]] = field(default_factory=dict)
    # Patient date of birth — never used as onset
    patient_dob: Optional[str] = None

    def summary_for_prompt(self) -> str:
        """Compact text summary of currently known conditions for injection into next prompt."""
        if not self.seen_conditions:
            return ""
        lines = []
        for cname, note_ids in self.seen_conditions.items():
            lines.append(f"  - {cname} (seen in: {', '.join(note_ids)})")
        return "\n".join(lines)

    def add_mentions(self, mentions: List[ConditionMention]):
        for m in mentions:
            self.all_mentions.append(m)
            key = m.condition_name.lower().strip()
            if key not in self.seen_conditions:
                self.seen_conditions[key] = []
            if m.note_id not in self.seen_conditions[key]:
                self.seen_conditions[key].append(m.note_id)


HISTORY_SECTIONS = {
    "medical history", "past medical history", "pmh",
    "history", "background", "previous history",
    "surgical history", "family history", "social history",
}


def get_source_section(sections: Dict, evidence_lines: List[int]) -> Optional[str]:
    """
    Return the most clinically 'active' section containing any evidence line.
    Prefers Diagnoses > Medical History > anything else.
    Used to determine whether a condition is a new finding or historical mention.
    """
    if not sections or not evidence_lines:
        return None

    found = {}  # section_name → tier (1=diagnoses, 2=history, 3=other)
    for ln in evidence_lines:
        for sec_name, (start, end) in sections.items():
            if start <= ln <= end:
                name_lower = sec_name.lower()
                if any(h in name_lower for h in HIGH_CONFIDENCE_SECTIONS):
                    found[sec_name] = 1
                elif any(h in name_lower for h in HISTORY_SECTIONS):
                    found[sec_name] = found.get(sec_name, 2)
                else:
                    found[sec_name] = found.get(sec_name, 3)

    if not found:
        return None
    # Return the section with the lowest tier number (most active)
    best = min(found, key=lambda s: found[s])
    return best.lower()


def structural_confidence_boost(
    base_confidence: float,
    sections: Dict,
    evidence_lines: List[int],
) -> float:
    """
    Adjust LLM-reported confidence based on which section the evidence appears in.
    This is the (B) structural signal heuristic.
    """
    if not sections or not evidence_lines:
        return base_confidence

    max_boost = 0.0
    for line_no in evidence_lines:
        for section_name, (start, end) in sections.items():
            if start <= line_no <= end:
                name_lower = section_name.lower()
                if any(h in name_lower for h in HIGH_CONFIDENCE_SECTIONS):
                    max_boost = max(max_boost, 0.15)
                elif any(h in name_lower for h in MEDIUM_CONFIDENCE_SECTIONS):
                    max_boost = max(max_boost, 0.05)
                elif any(h in name_lower for h in LOW_CONFIDENCE_SECTIONS):
                    max_boost = max(max_boost, -0.10)

    adjusted = min(1.0, max(0.0, base_confidence + max_boost))
    return adjusted


def ensemble_merge(
    mentions_v1: List[Dict],
    mentions_v2: List[Dict],
    confidence_threshold: float = 0.6,
) -> List[Dict]:
    """
    Merge two extraction runs. Conditions appearing in both → higher confidence.
    Conditions appearing in only one → lower confidence (flag for verification).
    
    This is the (Option C) ensemble disagreement check.
    """
    def normalize(name: str) -> str:
        return name.lower().strip().replace("-", " ").replace("_", " ")

    v1_map = {normalize(m["condition_name"]): m for m in mentions_v1}
    v2_map = {normalize(m["condition_name"]): m for m in mentions_v2}

    merged = []

    all_keys = set(v1_map.keys()) | set(v2_map.keys())
    for key in all_keys:
        in_v1 = key in v1_map
        in_v2 = key in v2_map

        if in_v1 and in_v2:
            # Agreement → boost confidence
            m = v1_map[key].copy()
            m["confidence"] = min(1.0, (m["confidence"] + v2_map[key]["confidence"]) / 2 + 0.15)
            m["confidence_reason"] += " [ensemble: both prompts agree]"
            merged.append(m)
        elif in_v1:
            m = v1_map[key].copy()
            m["confidence"] = max(0.0, m["confidence"] - 0.15)
            m["confidence_reason"] += " [ensemble: only prompt-1 found this]"
            merged.append(m)
        else:
            m = v2_map[key].copy()
            m["confidence"] = max(0.0, m["confidence"] - 0.15)
            m["confidence_reason"] += " [ensemble: only prompt-2 found this]"
            merged.append(m)

    return merged


class LocalExtractor:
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

    def _extract_from_note(
        self,
        note: Note,
        prior_summary: str,
        prompt_variant: int = 1,
    ) -> List[Dict]:
        """Run LLM extraction on a single note."""
        messages = local_extraction_prompt(
            note_id=note.note_id,
            note_content=note.content,
            note_lines=note.lines,
            encounter_date=note.encounter_date or "unknown",
            sections=note.sections,
            taxonomy_summary=self.taxonomy_summary,
            prior_conditions_summary=prior_summary,
            prompt_variant=prompt_variant,
            patient_dob=note.patient_dob,
        )
        lbl = f"extract {note.note_id}" + (f" v{prompt_variant}" if prompt_variant > 1 else "")
        raw = call_llm(
            self.llm_config, messages, response_format="json", label=lbl,
            max_output_tokens=32768, debug=self.debug,
        )
        parsed = parse_json_response(raw)
        return parsed.get("conditions", [])

    def _verify_condition(self, condition: Dict, note: Note) -> Dict:
        """Run verification LLM call for low-confidence conditions."""
        messages = verification_prompt(
            condition=condition,
            note_id=note.note_id,
            note_content=note.content,
            taxonomy_summary=self.taxonomy_summary,
        )
        raw = call_llm(
            self.llm_config, messages, response_format="json",
            label=f"verify {condition.get('condition_name','?')} in {note.note_id}",
            max_output_tokens=1024, debug=self.debug,
        )
        parsed = parse_json_response(raw)

        verdict = parsed.get("verdict", "confirm")
        if verdict == "reject":
            return None
        elif verdict == "modify":
            return parsed.get("corrected_condition", condition)
        else:
            return condition

    def _process_note(self, note: Note, state: PatientState) -> List[ConditionMention]:
        """
        Extract conditions from a single note, with optional ensemble + verification.
        Returns list of ConditionMention objects.
        """
        prior_summary = state.summary_for_prompt()

        print(
            f"  [{note.note_id}] extracting"
            f" (encounter: {note.encounter_date or 'unknown'},"
            f" {len(state.seen_conditions)} prior conditions known)",
            flush=True,
        )
        if self.verbose:
            print(f"    Extracting from {note.note_id} "
                  f"(encounter: {note.encounter_date}, "
                  f"prior conditions: {len(state.seen_conditions)})")

        conditions_v1 = self._extract_from_note(note, prior_summary, prompt_variant=1)

        if self.ensemble:
            # Second prompt variant for self-consistency
            conditions_v2 = self._extract_from_note(note, prior_summary, prompt_variant=2)
            raw_conditions = ensemble_merge(conditions_v1, conditions_v2, self.confidence_threshold)
        else:
            raw_conditions = conditions_v1

        # Apply structural confidence adjustment + optional verification
        mentions = []
        for cond in raw_conditions:
            # Structural confidence boost/penalty
            evidence_lines = [e.get("line_no", 0) for e in cond.get("evidence", [])]
            adjusted_conf = structural_confidence_boost(
                cond.get("confidence", 0.8),
                note.sections,
                evidence_lines,
            )
            cond["confidence"] = adjusted_conf

            # Verification pass for low-confidence conditions
            if adjusted_conf < self.confidence_threshold:
                if self.verbose:
                    print(f"      [VERIFY] {cond['condition_name']} "
                          f"(conf={adjusted_conf:.2f}): {cond.get('confidence_reason', '')}")
                cond = self._verify_condition(cond, note)
                if cond is None:
                    continue

            mention = ConditionMention(
                note_id=note.note_id,
                condition_name=cond.get("condition_name", ""),
                category=cond.get("category", ""),
                subcategory=cond.get("subcategory", ""),
                status=cond.get("status", "active"),
                onset_hint=cond.get("onset_hint"),
                confidence=cond.get("confidence", 0.8),
                confidence_reason=cond.get("confidence_reason", ""),
                evidence=[
                    {"note_id": note.note_id, **e}
                    for e in cond.get("evidence", [])
                ],
                encounter_date=note.encounter_date,
                source_section=get_source_section(note.sections, evidence_lines),
            )
            mentions.append(mention)

        print(f"  [{note.note_id}] → {len(mentions)} conditions extracted", flush=True)
        if self.verbose:
            print(f"      → {len(mentions)} conditions extracted")

        return mentions

    def extract_stateful(self, notes: List[Note]) -> PatientState:
        """
        (A) Stateful sequential extraction:
          state_0 = empty
          for each note_t:
            mentions_t = extract(note_t, state_t)
            state_t+1 = merge(state_t, mentions_t)
          return state_final
        """
        state = PatientState(patient_id="")

        for note in notes:
            if note.patient_dob and state.patient_dob is None:
                state.patient_dob = note.patient_dob
            mentions = self._process_note(note, state)
            state.add_mentions(mentions)

        return state
