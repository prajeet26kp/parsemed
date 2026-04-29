"""
writer.py — writes final patient JSON output
"""

import json
from pathlib import Path
from typing import Dict, List


def _clean_condition(condition: Dict) -> Dict:
    """
    Post-processing safety net for LLM output issues:
    - Strip category prefix from subcategory (e.g. "cancer.primary_malignancy" → "primary_malignancy")
    """
    c = dict(condition)
    category = c.get("category", "")
    subcategory = c.get("subcategory", "")
    prefix = category + "."
    if subcategory.startswith(prefix):
        c["subcategory"] = subcategory[len(prefix):]
    return c


def write_output(patient_id: str, conditions: List[Dict], out_path: Path):
    output = {
        "patient_id": patient_id,
        "conditions": [_clean_condition(c) for c in conditions],
    }
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
