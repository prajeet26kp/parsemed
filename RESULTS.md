# Results and Iteration Log

This document describes the problems encountered during development and evaluation of the clinical condition extraction pipeline, the fixes applied, and how scores changed at each step.

Evaluation was done on 4 training patients: patient_06, patient_14, patient_16, patient_17.

---

## Score progression

| Version | Condition F1 | Precision | Recall | Status acc. | Onset acc. | Evidence F1 |
|---------|-------------|-----------|--------|-------------|------------|-------------|
| v1 baseline | 0.771 | -- | -- | 0.757 | 0.344 | 0.677 |
| v2 DOB fix | 0.795 | -- | -- | 0.789 | 0.503 | 0.701 |
| v3 eval + evidence fix | 0.755* | 0.734* | 0.783* | 0.813* | 0.509* | 0.732* |
| v4 recall boost | 0.753 | 0.661 | 0.872 | 0.790 | 0.560 | 0.751 |
| v5 re-run | 0.756 | 0.652 | 0.879 | 0.759 | 0.572 | 0.760 |
| v6 final | 0.839 | 0.800 | 0.891 | 0.833 | 0.666 | 0.756 |

*v3 scores reflect the improved evaluation script applied to older output files. Not directly comparable to v1/v2 which used the original evaluator.

---

## Issue 1: Subcategory format had category prefix

**Detected in:** v1 baseline run.

**What happened:** The pipeline was outputting `"subcategory": "cancer.primary_malignancy"` but the schema requires just `"primary_malignancy"`. Every taxonomy validation check failed because of this prefix.

**Root cause:** `build_taxonomy_summary()` in `prompts.py` was rendering subcategories with their parent category prepended. The LLM learned this format from the prompt and reproduced it in outputs.

**Fix:** `prompts.py` updated so subcategories render without prefix. `writer.py` got a safety strip to remove any remaining `category.` prefix before writing JSON.

**Impact:** Unblocked all subsequent taxonomy-based evaluation.

---

## Issue 2: Onset date was the patient's date of birth

**Detected in:** v1 baseline. Onset accuracy was 0.344.

**What happened:** The patient DOB (e.g. `05/29/1953`) was appearing as the onset for nearly every condition.

**Root cause:** Two separate causes:

1. The loader's `extract_encounter_date()` was skipping DOB-keyword lines entirely to avoid picking up the DOB. In many notes the keyword ("born on") appeared on one line and the date wrapped to the next. Skipping the keyword line still left the bare date line exposed, so the next date found was sometimes the DOB.

2. The LLM was seeing the DOB in the note header and outputting it as `onset_hint` despite a prompt rule saying not to. Generic rules like "never use the patient's date of birth" were not reliable enough.

**Fix (loader.py):** Rewrote `extract_encounter_date()`. Instead of skipping DOB lines, it now collects all DOB date strings into a blacklist first, then searches all header lines stripping blacklisted dates before matching. This preserves encounter dates that appear on the same line as the DOB label.

**Fix (prompts.py):** The exact DOB string is now injected into every extraction prompt and reconciliation prompt as a named constant: `"CRITICAL: PATIENT DATE OF BIRTH IS 05/29/1953. NEVER use 05/29/1953 as onset_hint."` Naming the specific date was significantly more reliable than a generic rule.

**Fix (reconciler.py):** Hard blacklist in `_rule_based_reduction`: any `onset_hint` matching `patient_dob` is discarded, falling back to `encounter_date`. This catches cases where the LLM ignores the prompt.

**Impact:** Onset accuracy 0.344 -> 0.503.

---

## Issue 3: Reconciler was dropping evidence

**Detected in:** v1/v2. Evidence F1 was 0.677.

**What happened:** The rule-based stage of `reconciler.py` correctly aggregated all evidence spans from every note for each condition. The LLM reconciliation stage (Stage 2) was free to choose its own evidence and routinely dropped spans from later notes, brief list appearances, and imaging sections.

**Example:** `myxoid liposarcoma` (patient_14) had 13 evidence items across 7 notes in ground truth. The pipeline was outputting 4-6, missing all brief follow-up mentions.

**Fix:** `_merge_rule_and_llm` in `reconciler.py` was changed to force-union evidence from all matching rule-based conditions into the LLM output. A new helper `_find_matching_rule_conditions` does fuzzy matching between LLM conditions and rule groups (exact key first; fallback: same taxonomy bucket + token overlap >= 0.3). The reconciliation prompt also got an "evidence is mandatory" rule stating that all input evidence spans must appear in the output.

**Impact:** Evidence F1 0.677 -> 0.732.

---

## Issue 4: Symptoms and treatment side-effects extracted as conditions

**Detected in:** v3/v4 eval. Precision was 0.661-0.734.

**What happened:** The pipeline was extracting things that are not standalone diagnoses:
- Symptoms that are part of a named diagnosis (odynophagia, dysphagia in a patient with throat cancer)
- Radiation/chemotherapy side-effects (radiodermatitis, enoral mucositis)
- Bare lab findings with no named diagnosis (thrombocytosis as a number, not a diagnosis)
- Complications labeled as functional categories (Post-Intensive-Care Syndrome)

Ground truth does not include any of these.

**Fix (prompts.py):** Added an explicit `WHAT NOT TO EXTRACT` section to both extraction prompt variants:
- Symptoms that are components of an already-extracted diagnosis
- Transient treatment side-effects unless independently documented as a diagnosis
- Pure lab values or vital signs (only extract if the note gives the finding a named diagnosis)
- Medications and procedures

**Impact:** Contributed to precision improving from 0.652 to 0.800.

---

## Issue 5: Missing conditions from imaging and lab sections

**Detected in:** v2. Recall was 0.783.

**What happened:** The pipeline was missing conditions buried in radiology/imaging report sections and conditions named only in lab result tables. These do not appear in dedicated diagnosis sections, so the LLM treated them as lower-priority text.

**Examples:**
- Left ventricular and left atrial enlargement (patient_14) -- single line in echo report
- Calcified pulmonary granuloma (patient_14) -- imaging report
- Peripheral artery disease with iliac artery stenting (patient_14) -- one-line imaging mention
- Cerebral edema, Subdural hematoma, MCA-ACA infarcts (patient_16) -- serial CT reports
- Staphylococcus epidermidis catheter infection (patient_17) -- narrative text
- Lymphopenia (patient_06) -- lab result table

**Fix (prompts.py):** Added an explicit `WHAT TO EXTRACT` section listing:
- Imaging findings that represent a distinct named condition
- Lab-confirmed diagnoses named in the note
- `"Status post [procedure] for [condition]"` -> extract the condition as resolved (major conditions only)
- Conditions in comorbidity bullet lists even if no further description follows

**Impact:** Recall 0.783 -> 0.872. Confirmed recovery of lymphopenia, cervical degenerative changes, left ventricular enlargement, cerebral edema, subdural hematoma, cerebral infarct, congenital liver cyst, Staphylococcus epidermidis infection.

---

## Issue 6: Evaluation script was producing garbage matches

**Detected in:** v3. Condition F1 appeared 0.771 but on inspection matched pairs were wrong.

**What happened:** The original evaluator used a flat similarity threshold of 0.35. Since conditions in the same taxonomy bucket got a 0.3 boost automatically, conditions with near-zero name similarity could match completely different conditions. Cross-category garbage matches also occurred when shared tokens like "disease" pushed similarity above the threshold.

**Examples of bad matches:**
- "Chronic kidney disease" matched "Degenerative cervical spine disease" (both have "disease")
- "Myocarditis" matched "Persistent foramen ovale" (same subcategory, name similarity 0.086)
- "ARDS" failed to match "Acute respiratory distress syndrome (ARDS)" (abbreviation not expanded)
- "Cerebrovascular accident (apoplexy)" lost "(apoplexy)" due to parenthetical stripping

**Fix (evaluate.py):** Three-tier minimum similarity gate:
- Same category + subcategory: name similarity >= 0.18
- Same category, different subcategory: name similarity >= 0.38
- Different category: name similarity >= 0.55

Added medical abbreviation expansion in `normalize_name()` (ARDS, CAD, DVT, TBI, NIDDM, and others). Removed the parenthetical stripping that was incorrectly erasing content from condition names.

**Impact:** Evaluation is now accurate. v3 F1 re-scored to 0.755 after these fixes -- the apparent drop from 0.795 reflects fewer garbage true positives being counted, not a real regression.

---

## Issue 7: LLM paraphrased condition names instead of using note terminology

**Detected in:** v3. Spotted during error analysis.

**What happened:** The LLM substituted clinical synonyms for the exact terms in the notes. This creates FP+FN pairs where the condition was found but named differently, making it impossible for the evaluator to match them.

**Examples:**
- Note says "Status post apoplexy", LLM outputs "Stroke", GT has "Cerebrovascular accident (apoplexy)"
- Note says "polyposis coli", LLM outputs "Colonic polyps", GT has "Polyposis coli"

**Fix (prompts.py):** Added leading rule to both extraction variants: `"condition_name: use the EXACT term from the note. Do NOT substitute synonyms or translate to alternative clinical terms."`

---

## Issue 8: Over-eager "status post" extraction

**Detected in:** v4, after Issue 5 fix introduced the status-post rule.

**What happened:** The rule "status post X for condition Y -> extract Y as resolved" was applied too broadly. Routine surgical history like "status post appendectomy" caused `Appendicitis` to appear as a condition in multiple patients, even when GT never included it.

**Fix (prompts.py):** Scoped the rule to major named historical conditions (cancer resection, major organ surgery). Added explicit exclusion: "Do NOT extract routine incidental surgical history (appendectomy, tonsillectomy) unless the underlying condition is independently listed as a prior diagnosis."

---

## Issue 9: Trauma sub-injuries extracted as separate conditions

**Detected in:** v4. patient_16 (TBI patient).

**What happened:** Sub-injuries described in imaging reports were being extracted as separate conditions alongside the primary TBI diagnosis. GT lists these only if they appear independently in a diagnosis section.

**False positives:** "Fracture of the cranial vault", "Fracture of the skull base" (both sub-components of TBI).

**Fix (prompts.py):** Added rule: "Do not re-extract sub-injuries already described as part of the main trauma diagnosis. If 'traumatic brain injury with skull fractures' is the primary diagnosis, do not separately list each fracture unless it is independently listed in a diagnosis section."

---

## Issue 10: JSON parse failure on trailing garbage

**Detected in:** Intermittently during pipeline runs.

**What happened:** Some LLM responses returned valid JSON followed by extra closing characters (e.g. `}\n}\n]\n}\n}`). Python's `json.loads()` raises `ValueError: Extra data` on these, crashing the pipeline.

**Fix (llm.py):** Added a second parse attempt using `json.JSONDecoder().raw_decode(text)`, which stops at the first complete JSON value and ignores trailing content. This runs before the existing string-repair pass.

---

## Issue 11: Social history extracted as conditions

**Detected in:** v5. precision 0.652.

**What happened:** "Nicotine abuse" appeared as a false positive in both patient_06 and patient_14. Smoking history is documented in social history sections and never appears in ground truth labels.

**Fix (prompts.py):** Added to WHAT NOT TO EXTRACT: "Social/lifestyle history (tobacco use, nicotine use, alcohol use) -- these are risk factors, not diagnoses."

---

## Issue 12: Near-duplicate sub-components alongside complete diagnosis

**Detected in:** v5 error analysis.

**What happened:** When a condition was named completely in a Diagnoses section, the pipeline also extracted a partial sub-component version from imaging or narrative text, producing a duplicate FP.

**Examples:**
- "Coronary artery disease" (TP) + "Coronary artery sclerosis" (FP) -- patient_14
- "Right abducens nerve palsy and facial nerve palsy" (TP) + "Facial nerve palsy" (FP) -- patient_16

**Fix (prompts.py):** Added to WHAT NOT TO EXTRACT: "Near-duplicate sub-components: if you are already extracting a more complete condition that subsumes a finding, do not separately list the sub-finding."

---

## Issue 13: Acute conditions not marked resolved at discharge

**Detected in:** v4. Status accuracy dropped from 0.813 to 0.759 after recall boost.

**What happened:** patient_16 is a trauma/ICU patient. Ground truth marks many acute conditions as `resolved` (the patient recovered and was discharged). The pipeline defaulted all of them to `active`. No prompt guidance told the LLM to infer resolution from discharge context.

**Conditions wrongly marked active (9 total):** Anemia, Cerebral edema, Subarachnoid hemorrhage, Internal carotid artery dissection, Subdural hematoma, Rhabdomyolysis, Deep vein thrombosis, Pseudomonas aeruginosa infection, Fracture of the mastoid.

**Fix (prompts.py local extraction):** Added STATUS GUIDANCE section: for acute conditions (infections, hemorrhages, fractures, trauma complications), if the current note is a discharge summary or follow-up where the condition is no longer actively managed, use `resolved`.

**Fix (prompts.py reconciliation):** Added rule: "If the most recent note is a discharge summary or outpatient follow-up, and an acute condition is no longer listed as active or under management, set status = resolved."

**Impact:** Status accuracy 0.759 -> 0.833.

---

## Issue 14: Onset still picking wrong date after section-aware fix

**Detected in:** v5. Onset accuracy was 0.572 after the section-aware encounter date fix.

**What happened:** `_merge_rule_and_llm` in `reconciler.py` was using `>` to compare rule-based onset specificity against LLM onset specificity, meaning the LLM's date won ties. The LLM frequently output a date that was technically equally specific but wrong (encounter date of the note where it was mentioned, not the true onset).

**Fix (reconciler.py):** Changed merge logic so the rule-based onset wins unless it is null. The rule-based reduction is section-aware (skips Medical History encounter dates) and deterministic, making it more reliable than the LLM for onset selection. LLM onset is only used as a fallback when the rule-based result is null.

**Impact:** Onset accuracy 0.572 -> 0.666.

---

## Issue 15: Evidence F1 temporary regression from junk placeholder items

**Detected in:** v6 eval. Evidence F1 dropped from 0.760 to 0.725 after force-union was added.

**What happened:** The LLM reconciler sometimes emitted placeholder evidence items with `line_no=0` and empty or whitespace-only `span`. The force-union pulled these into the output, diluting precision.

**Fix (reconciler.py):** Added filter in `_merge_rule_and_llm`: drop any evidence item where `span` is empty/whitespace or `line_no=0` before final output.

**Impact:** Evidence F1 recovered from 0.725 back to 0.756.

---

## Remaining limitations

- **GT scope mismatch:** Some remaining false positives are real conditions that the ground truth simply did not annotate (Meniere's disease and Cataract in patient_14; Vasosclerosis in patient_06). These will appear as FPs regardless of prompt changes.
- **Onset for encounter-date-less notes:** A few notes have no parseable encounter date and no stated onset_hint. Onset is null in these cases.
- **Condition merging:** Near-duplicate names occasionally slip through the reconciler's normalized-name deduplication and produce two entries for the same condition.
