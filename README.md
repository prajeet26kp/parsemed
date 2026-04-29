# Clinical Condition Extraction Pipeline

A pipeline that reads longitudinal clinical notes for multiple patients and outputs structured JSON containing every documented medical condition, its status, onset date, and textual evidence.

---

## Setup

**Requirements:** Python 3.9+

```bash
pip install -r requirements.txt
```

**Environment variables (required):**

```bash
export OPENAI_API_KEY="your-key-here"
export OPENAI_BASE_URL="https://your-api-endpoint"
export OPENAI_MODEL="your-model-name"
```

---

## Running the pipeline

```bash
python -m pipeline.main \
  --data-dir ./data/dev \
  --patient-list ./patients.json \
  --output-dir ./output
```

`patients.json` is a JSON array of patient IDs, e.g. `["patient_01", "patient_02"]`.

**All CLI arguments:**

| Argument | Default | Description |
|---|---|---|
| `--data-dir` | (required) | Path to the data directory containing patient subdirectories |
| `--patient-list` | (required) | Path to JSON file with list of patient IDs to process |
| `--output-dir` | (required) | Directory to write output JSON files |
| `--taxonomy` | auto-discovered | Path to `taxonomy.json` (searched in data-dir and parent if not set) |
| `--temperature` | 0.0 | LLM sampling temperature |
| `--confidence-threshold` | 0.6 | Conditions below this confidence trigger a verification LLM call |
| `--ensemble` | off | Run two prompt variants and merge by agreement (2x cost) |
| `--verbose` | off | Detailed per-note logging |
| `--debug` | off | Print full prompts sent to the LLM before each call |

---

## Input format

```
data/
  patient_XX/
    text_0.md       <- earliest note
    text_1.md
    text_2.md
    ...
  taxonomy.json     <- valid category/subcategory vocabulary
```

Notes are `.md` files named `text_N.md` and processed in numeric order.

---

## Output format

One JSON file per patient written to `--output-dir/patient_XX.json`:

```json
{
  "patient_id": "patient_XX",
  "conditions": [
    {
      "condition_name": "Type 2 diabetes mellitus",
      "category": "metabolic",
      "subcategory": "diabetes",
      "status": "active",
      "onset": "March 2018",
      "evidence": [
        { "note_id": "text_0", "line_no": 12, "span": "Type 2 diabetes mellitus" },
        { "note_id": "text_2", "line_no": 8, "span": "T2DM — well controlled" }
      ]
    }
  ]
}
```

`status` is one of `active`, `resolved`, or `suspected`.
`onset` is the earliest explicitly documented date for the condition (null if none found).

---

## Evaluation

Run against labeled data to get F1 scores:

```bash
python evaluate.py \
  --output-dir ./output/train \
  --labels-dir ./data/train/labels \
  --per-patient
```

Add `--verbose` for per-condition match details.

---

## Architecture

The pipeline has three conceptual layers that are all active simultaneously.

### (A) Stateful sequential extraction

Notes are processed in chronological order. Each note's extraction prompt includes a compact summary of conditions already found in prior notes. This gives the LLM cross-note coreference context without requiring a graph structure.

```
state_0 -> note_0 -> state_1 -> note_1 -> state_2 -> ...
```

### (B) Cascaded two-stage pipeline

Stage 1 (`extractor.py`) runs per-note. Stage 2 (`reconciler.py`) runs globally after all notes are processed. Each stage uses a separate LLM call with a different task.

```
Stage 1: Local extraction (per note)    -> extractor.py
Stage 2: Global reconciliation          -> reconciler.py
```

The reconciler does rule-based pre-grouping (abbreviation normalization, taxonomy bucketing) then an LLM call for semantic deduplication (e.g. "DM" == "T2DM").

### (C) Temporal reduction

Status and onset are computed as reductions over the ordered mention sequence:

```
status = last occurrence across all notes
onset  = earliest explicitly stated date (onset_hint > encounter_date fallback)
```

The status reduction handles recurrence: `resolved -> active` is treated as a recurrence and returns `active`.

### Confidence scoring

Each extracted condition gets a confidence score adjusted by which section of the note it appears in:

```
Diagnoses section      +0.15
Medical History        +0.05
Narrative / Exam       -0.10
```

Conditions below the confidence threshold trigger a separate verification LLM call. The `--ensemble` flag runs two prompt variants per note and boosts confidence for conditions that appear in both.

---

## File index

```
pipeline/main.py          CLI entrypoint
pipeline/loader.py        Reads text_N.md files, extracts encounter dates and sections
pipeline/extractor.py     Stateful per-note extraction with confidence scoring
pipeline/reconciler.py    Rule-based pre-grouping and LLM reconciliation
pipeline/prompts.py       All prompt templates
pipeline/llm.py           OpenAI-compatible API wrapper with retries and token tracking
pipeline/writer.py        Writes output JSON
evaluate.py               Evaluation script (greedy bipartite matching, F1 scoring)
```
