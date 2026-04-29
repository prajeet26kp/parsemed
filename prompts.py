"""
prompts.py
----------
All LLM prompt templates in one place for easy tuning and experimentation.
"""

import json
from typing import Any, Dict, List


def build_taxonomy_summary(taxonomy: Dict) -> str:
    """Render taxonomy as a compact string for prompt injection."""
    lines = []

    # Categories + subcategories
    lines.append("=== CONDITION TAXONOMY ===")
    # Support both "condition_categories" (actual) and "categories" (legacy)
    cats = taxonomy.get("condition_categories", taxonomy.get("categories", taxonomy))
    if isinstance(cats, dict):
        for cat_key, cat_val in cats.items():
            if isinstance(cat_val, dict) and "subcategories" in cat_val:
                lines.append(f"\nCategory: {cat_key}")
                for sub_key, sub_val in cat_val["subcategories"].items():
                    desc = sub_val.get("description", "") if isinstance(sub_val, dict) else sub_val
                    # subcategory shown WITHOUT category prefix so the LLM outputs just "primary_malignancy"
                    lines.append(f"  subcategory={sub_key}: {desc}")
            elif isinstance(cat_val, dict):
                lines.append(f"\nCategory: {cat_key}")
                for sub_key, sub_desc in cat_val.items():
                    if sub_key not in ("description", "examples", "notes"):
                        lines.append(f"  subcategory={sub_key}: {sub_desc}")

    # Support both "status_values" (actual) and "status" (legacy)
    status_block = taxonomy.get("status_values", taxonomy.get("status"))
    if status_block:
        lines.append("\n=== STATUS DEFINITIONS ===")
        for status_key, status_def in status_block.items():
            if isinstance(status_def, dict):
                lines.append(f"  {status_key}: {status_def.get('description', status_def.get('definition', ''))}")
            else:
                lines.append(f"  {status_key}: {status_def}")

    # Disambiguation rules
    if "disambiguation_rules" in taxonomy:
        lines.append("\n=== DISAMBIGUATION RULES ===")
        for rule in taxonomy["disambiguation_rules"]:
            if isinstance(rule, dict):
                lines.append(f"  - {rule.get('rule', '')}: {rule.get('explanation', '')}")
            else:
                lines.append(f"  - {rule}")

    return "\n".join(lines)


def local_extraction_prompt(
    note_id: str,
    note_content: str,
    note_lines: List[str],
    encounter_date: str,
    sections: Dict,
    taxonomy_summary: str,
    prior_conditions_summary: str = "",
    prompt_variant: int = 1,
    patient_dob: str = None,
) -> List[Dict[str, str]]:
    """
    Prompt for per-note local extraction.
    
    prompt_variant: 1 = default, 2 = alternative phrasing for ensemble
    """

    section_info = ", ".join(list(sections.keys())[:8]) if sections else "unknown"

    # Numbered lines for precise line_no extraction
    numbered = "\n".join(
        f"{i+1}: {line}" for i, line in enumerate(note_lines)
    )

    prior_block = ""
    if prior_conditions_summary:
        prior_block = f"""
## Previously Identified Conditions (from earlier notes)
{prior_conditions_summary}

Use this context to:
- Recognize when this note references a previously seen condition (even if named differently)
- Identify new conditions not yet in the state
- Update status if this note changes the condition's status
"""

    dob_warning = (
        f"\nCRITICAL — PATIENT DATE OF BIRTH IS {patient_dob}. "
        f"NEVER use {patient_dob} (or any rephrasing of it) as onset_hint for any condition. "
        f"It is a demographic field, not a medical onset date."
    ) if patient_dob else (
        "\nNEVER use the patient's date of birth as onset_hint — DOB is a demographic field, not a medical onset date."
    )

    if prompt_variant == 1:
        task_instruction = f"""
For each condition found, extract:
- condition_name: use the standard full clinical name. Prefer the term from a Diagnoses section if available. Never use abbreviations (write "Obstructive sleep apnea syndrome", not "OSAS"; "Cerebrovascular accident", not "CVA"). Do not translate to unrelated synonyms (e.g. note says "apoplexy" → use "apoplexy", not "stroke"; note says "polyposis coli" → use "polyposis coli", not "colonic polyps"). Do NOT extract the name of a procedure as a condition (e.g. "Hip replacement" is a procedure — the condition is "Osteoarthritis of the hip").
- category and subcategory: must be valid keys from the taxonomy
- status: active | resolved | suspected — based on how this note describes it
- onset_hint: any date/time reference associated with when this condition started
- confidence: 0.0-1.0 — how certain you are this is a real condition (not negated, not hypothetical)
- confidence_reason: brief reason for the confidence score
- evidence: list of {{line_no, span}} — exact text spans supporting this condition

WHAT TO EXTRACT:
1. Named diagnoses in any section: Diagnoses, Other Diagnoses, Medical History, Comorbidities.
2. Imaging/radiology findings that are independently named pathological conditions — e.g. "cerebral edema", "subdural hematoma", "subarachnoid hemorrhage", "calcified granuloma", "degenerative changes of the spine", "left ventricular enlargement", "pleural effusion", "infarct". Extract each as a separate condition even if briefly mentioned in a radiology report.
3. Lab findings: extract if the note explicitly names the condition (e.g. "Lymphopenia", "Anemia" written as a label or named finding), OR if a lab result section shows a value clearly outside the reference range with a standard named condition (Lymphopenia from low lymphocyte count, Anemia from low hemoglobin). Do NOT extract conditions solely from the fact that a number is slightly abnormal — only when the condition has a clear clinical name.
4. "Status post [procedure]" for a MAJOR named condition: extract the underlying condition as resolved ONLY for significant standalone diagnoses (cancer resection, major vascular surgery, organ transplant). Do NOT extract routine surgical history (appendectomy, tonsillectomy, cataract surgery, hip replacement) as conditions unless the underlying disease is explicitly listed as a prior diagnosis in its own right.
5. Conditions listed in bullet points or comorbidity lists — extract every single one even if no further description follows.

WHAT NOT TO EXTRACT:
- Symptoms (dyspnea, dysphagia, odynophagia, pain, fatigue, nausea) — only if listed as a standalone diagnosis in a Diagnoses section
- Social/lifestyle history (tobacco use, nicotine dependence, alcohol use, drug use) — these are risk factors, not diagnoses; do not extract them as conditions
- Transient treatment side effects (radiodermatitis, mucositis, lymphedema from treatment) unless they have their own named diagnosis entry in a Diagnoses section
- Procedures themselves (surgery, biopsy, replacement, resection) — extract the underlying condition, not the procedure
- Individual bone fractures that are sub-listed within a broader trauma diagnosis description in an imaging report — HOWEVER, extract independent intracranial/systemic findings (cerebral edema, subdural hematoma, ventriculitis, hemorrhage, infarct) even if mentioned alongside a trauma diagnosis, because these are distinct pathological conditions
- Near-duplicate sub-components: if you are already extracting a more complete condition that subsumes a finding, do not separately list the sub-finding. Example: if "Coronary artery disease" is in the diagnoses, do not also extract "Coronary artery sclerosis" from the imaging section for the same entity. Example: if "Right abducens nerve palsy and facial nerve palsy" is the diagnosis, do not also list "Facial nerve palsy" as a separate condition.
- Negated findings ("no evidence of X", "ruled out X") — confidence < 0.2

STATUS GUIDANCE:
- active: condition is currently present and being managed or monitored
- resolved: condition was present but has ended, been cured, or completed treatment
- suspected: condition is under investigation, not yet confirmed
- For acute conditions (infections, hemorrhages, fractures, trauma complications, rhabdomyolysis, DVT): if this note is a discharge summary or a late follow-up and the condition is no longer being actively treated or monitored, use resolved. Do not default to active for every acute condition just because it once was active.

EVIDENCE RULES:
- Cite every line in this note where the condition is mentioned — including brief mentions in lists, imaging summaries, and follow-up notes. Do not skip any mention.
- If the same condition appears multiple times in the note, include all occurrences in evidence.
- Separate entries for different anatomical sites (e.g. brain metastasis ≠ lung metastasis).
- Keep each evidence span under 80 characters.
{dob_warning}
"""
    else:
        # Variant 2: slightly different framing for ensemble
        task_instruction = f"""
Identify every medical diagnosis and clinically significant finding in this note.
For each one, provide:
- condition_name: full standard clinical name, no abbreviations. Prefer the term used in a Diagnoses section. Do not use procedure names as condition names (e.g. "Hip replacement" → the condition is "Osteoarthritis of the hip"). Do not translate terms to unrelated synonyms.
- category / subcategory: valid taxonomy keys
- status: what is the condition's current state in this note? (active/resolved/suspected)
- onset_hint: explicit date when this condition began, if stated. null otherwise.
- confidence: your certainty (0-1) that this is a genuine condition being asserted
- confidence_reason: why you gave this confidence
- evidence: [{{line_no, span}}] — every line in the note that mentions this condition. Keep spans under 80 characters.

SCOPE — extract ALL of:
- Named diagnoses in any section
- Imaging findings that are independently named pathological conditions (cerebral edema, subdural hematoma, effusion, infarct, hematoma, ventricular enlargement, degenerative changes, calcified granuloma). Always extract these even if they appear alongside a trauma diagnosis.
- Lab-confirmed conditions: either explicitly named as a diagnosis, OR clearly identifiable from a lab value outside reference range (Lymphopenia, Anemia, Thrombocytopenia)
- Major historical conditions implied by "status post [major procedure]" → resolved. Skip routine surgical history (appendectomy, tonsillectomy) unless listed as a prior diagnosis.

DO NOT extract:
- Symptoms (dysphagia, pain, dyspnea, nausea, fatigue) unless listed as a standalone diagnosis
- Social/lifestyle history (tobacco/nicotine use, alcohol, drug use) — risk factors, not diagnoses
- Treatment side effects (radiation dermatitis, mucositis) unless independently documented in a Diagnoses section
- Procedures themselves — extract the underlying condition instead
- Individual bone fractures sub-listed within a trauma narrative (but DO extract cerebral/systemic pathology alongside trauma)
- Near-duplicate sub-components already covered by a more complete named condition you are also extracting (e.g. "Coronary artery sclerosis" when "Coronary artery disease" is already the named diagnosis; "Facial nerve palsy" when "Right abducens nerve palsy and facial nerve palsy" is the full diagnosis)
- Negated findings (confidence > 0.2)
- Conditions outside the taxonomy

STATUS GUIDANCE:
- active: condition currently present and being managed
- resolved: condition ended, cured, or treatment completed
- suspected: under investigation, not yet confirmed
- For acute conditions (infections, hemorrhages, fractures, trauma complications): if this note is a discharge summary or follow-up where the condition is no longer actively managed, use resolved.

ONSET RULES:
- onset_hint = the date the condition was first documented or stated to have started. null if unknown.
{dob_warning}
"""

    system = f"""You are a clinical NLP specialist extracting structured medical conditions from physician notes.
You have deep knowledge of medical terminology, ICD-10 coding, and clinical documentation patterns.
Your extractions will be used to build a longitudinal patient condition summary.

{taxonomy_summary}"""

    user = f"""## Note ID: {note_id}
## Encounter Date: {encounter_date or "unknown"}
## Sections detected: {section_info}
{prior_block}

## Note Content (with line numbers):
{numbered}

---
{task_instruction}

Respond with a JSON object in this exact format:
{{
  "note_id": "{note_id}",
  "encounter_date": "<date string or null>",
  "conditions": [
    {{
      "condition_name": "...",
      "category": "...",
      "subcategory": "...",
      "status": "active|resolved|suspected",
      "onset_hint": "<date string or null>",
      "confidence": 0.0,
      "confidence_reason": "...",
      "evidence": [
        {{"line_no": 1, "span": "exact text from note"}}
      ]
    }}
  ]
}}"""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def verification_prompt(
    condition: Dict,
    note_id: str,
    note_content: str,
    taxonomy_summary: str,
) -> List[Dict[str, str]]:
    """
    Verification prompt for low-confidence conditions.
    Asks the LLM to re-examine a specific condition extraction.
    """
    system = f"""You are a senior clinical NLP reviewer. 
You will be shown a condition extraction that was flagged as low confidence.
Your job is to verify whether it is correct, incorrect, or needs adjustment.

{taxonomy_summary}"""

    user = f"""A condition extraction from note {note_id} was flagged for verification:

{json.dumps(condition, indent=2)}

## Full Note Content:
{note_content}

Please verify this extraction. Respond with JSON:
{{
  "verdict": "confirm | reject | modify",
  "reason": "brief explanation",
  "corrected_condition": {{ ... }}  // only if verdict is "modify", same schema as input
}}"""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def reconciliation_prompt(
    patient_id: str,
    all_mentions: List[Dict],
    taxonomy_summary: str,
    patient_dob: str = None,
) -> List[Dict[str, str]]:
    """
    Global reconciliation prompt.
    Takes all per-note condition mentions and produces the final deduplicated list.
    
    This is the (C) temporal reduction step:
      status = reduce(mentions, key=note_order, fn=last)
      onset  = reduce(mentions, key=note_order, fn=first_valid_stated_date)
    """
    system = f"""You are a clinical NLP specialist performing longitudinal patient record reconciliation.
You will receive all condition mentions extracted from a patient's notes across multiple encounters.
Your task is to produce a final, deduplicated condition list.

{taxonomy_summary}

KEY RECONCILIATION RULES:
1. DEDUPLICATION: Merge mentions of the same condition across notes into one entry.
   - Same condition may appear with different names ("DM", "diabetes", "T2DM" → same)
   - Different anatomical sites = different conditions (brain met ≠ liver met)
2. STATUS (temporal reduction): Use the status from the LATEST note where the condition appears.
   - Status transitions: suspected → active → resolved are valid progressions
   - If resolved then reappears, set status = active (recurrence)
3. ONSET (temporal reduction): Use the EARLIEST explicitly stated date.
   - Priority: stated date > note encounter date > null
   - A symptom's onset ≠ the underlying condition's onset
4. EVIDENCE (MANDATORY): Your output MUST include ALL evidence spans from the input mentions.
   - Go through every mention for each condition and include its evidence entry.
   - Do NOT summarize or drop evidence. If a condition appears in 7 notes, its evidence array must have entries from all 7 notes.
   - Missing evidence is an error.
5. TAXONOMY: Every condition must map to exactly one category.subcategory pair.
6. ONSET: Never use the patient's date of birth as onset.
7. ACUTE CONDITIONS AT DISCHARGE: If the most recent note (highest note_id) is a discharge summary or outpatient follow-up, and an acute condition (infection, fracture, hemorrhage, rhabdomyolysis, DVT, trauma complication, acute organ injury) is no longer listed as active or under management, set status = resolved. Do not default every acute condition to active simply because it was once active during hospitalization.""" + (
    f" The patient's DOB is {patient_dob} — reject this date as onset for every condition."
    if patient_dob else ""
)

    user = f"""## Patient: {patient_id}

## All condition mentions across all notes (chronologically ordered):
{json.dumps(all_mentions, indent=2)}

Produce the final deduplicated condition list. Respond with JSON:
{{
  "conditions": [
    {{
      "condition_name": "...",
      "category": "...",
      "subcategory": "...",
      "status": "active|resolved|suspected",
      "onset": "<date string or null>",
      "evidence": [
        {{"note_id": "text_N", "line_no": N, "span": "exact text"}}
      ]
    }}
  ]
}}"""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
