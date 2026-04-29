"""
loader.py
---------
Loads patient notes in chronological order (text_0, text_1, ...).
Returns structured Note objects with content and line-indexed spans.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class Note:
    note_id: str          # e.g. "text_0"
    path: Path
    lines: List[str]      # raw lines, 1-indexed access via lines[line_no - 1]
    content: str          # full text
    encounter_date: Optional[str] = None   # extracted from note header if present
    patient_dob: Optional[str] = None      # patient date of birth (never use as onset)
    sections: dict = field(default_factory=dict)  # section_name -> (start_line, end_line)


# Lines containing these are DOB / patient demographics — skip them entirely
_DOB_LINE_PATTERN = re.compile(
    r"\b(date\s+of\s+birth|d\.?o\.?b\.?|born|geburts|birth\s+date|birthdate)\b",
    re.IGNORECASE,
)

# Patterns for extracting encounter dates from note headers.
# Ordered from most specific (labelled) to least specific (bare date).
_DATE_PATTERNS = [
    # "Date of visit: ..." / "Encounter date: ..." / "Admission date: ..." / "Date: ..."
    # Excludes "date of birth" because we skip those lines before matching.
    re.compile(
        r"(?:encounter\s+date|date\s+of\s+(?:visit|admission|discharge|examination|report)|admission\s+date|date)\s*[:\-]\s*(.+)",
        re.IGNORECASE,
    ),
    # "15/03/2021" or "15-03-2021"
    re.compile(r"\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})\b"),
    # "March 2021"
    re.compile(r"\b((?:January|February|March|April|May|June|July|August|"
               r"September|October|November|December)\s+\d{4})\b", re.IGNORECASE),
]

# Common section header patterns in clinical notes
_SECTION_PATTERNS = re.compile(
    r"^#+\s*(.+)$|^([A-Z][A-Za-z\s\/]+):?\s*$",
    re.MULTILINE
)


_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})\b")
_NAMED_DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4})\b",
    re.IGNORECASE,
)
_NAMED_DATE_RE2 = re.compile(
    r"\b((?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)


def _extract_date_from_text(text: str) -> Optional[str]:
    """Pull the first date-like string from arbitrary text."""
    for pat in (_NUMERIC_DATE_RE, _NAMED_DATE_RE, _NAMED_DATE_RE2):
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return None


def extract_patient_dob(lines: List[str]) -> Optional[str]:
    """
    Extract the patient's date of birth from the first 15 lines.
    Handles cases where "born on" appears on one line and the date wraps to the next.
    """
    header_lines = lines[:15]
    for i, line in enumerate(header_lines):
        if _DOB_LINE_PATTERN.search(line):
            # Try date on same line first
            d = _extract_date_from_text(line)
            if d:
                return d
            # Date may have wrapped to the next line
            if i + 1 < len(header_lines):
                d = _extract_date_from_text(header_lines[i + 1])
                if d:
                    return d
    return None


def extract_encounter_date(lines: List[str]) -> Optional[str]:
    """
    Try to extract an encounter date from the first 15 lines of a note.

    DOB and encounter date often appear on the same sentence, sometimes across
    two lines when the sentence wraps. Strategy: collect all DOB dates first,
    then strip them from every header line before applying date patterns.
    This avoids discarding the encounter date when it appears on the same line
    as (or the line after) the DOB.
    """
    header_lines = lines[:15]

    # Collect all DOB date strings to blacklist
    dob_dates: set = set()
    for i, line in enumerate(header_lines):
        if _DOB_LINE_PATTERN.search(line):
            d = _extract_date_from_text(line)
            if d:
                dob_dates.add(d)
            elif i + 1 < len(header_lines):
                # DOB keyword with no date on this line → date wraps to next line
                d2 = _extract_date_from_text(header_lines[i + 1])
                if d2:
                    dob_dates.add(d2)

    # Search all header lines; strip known DOB dates before matching
    for pattern in _DATE_PATTERNS:
        for line in header_lines:
            search_line = line
            for dob_d in dob_dates:
                search_line = search_line.replace(dob_d, "")
            m = pattern.search(search_line)
            if m:
                candidate = m.group(1).strip()
                if candidate and candidate not in dob_dates:
                    return candidate

    return None


def extract_sections(lines: List[str]) -> dict:
    """
    Returns a dict mapping lowercase section name → (start_line, end_line) 1-indexed.
    Useful for structural confidence scoring.
    """
    sections = {}
    current_section = None
    current_start = 1

    for i, line in enumerate(lines, start=1):
        m = _SECTION_PATTERNS.match(line.strip())
        if m:
            header = (m.group(1) or m.group(2)).strip().lower()
            if current_section:
                sections[current_section] = (current_start, i - 1)
            current_section = header
            current_start = i

    if current_section:
        sections[current_section] = (current_start, len(lines))

    return sections


def note_sort_key(path: Path) -> int:
    """Sort text_0.md < text_1.md < ... by numeric suffix."""
    m = re.search(r"text_(\d+)", path.stem)
    return int(m.group(1)) if m else 0


def load_patient_notes(patient_dir: Path, verbose: bool = False) -> List[Note]:
    """
    Load all text_N.md files from patient_dir, sorted chronologically.
    Returns a list of Note objects.
    """
    note_paths = sorted(patient_dir.glob("text_*.md"), key=note_sort_key)

    if verbose:
        print(f"  Found {len(note_paths)} notes in {patient_dir.name}")

    notes = []
    for path in note_paths:
        content = path.read_text(encoding="utf-8")
        lines = content.splitlines()

        note = Note(
            note_id=path.stem,
            path=path,
            lines=lines,
            content=content,
            encounter_date=extract_encounter_date(lines),
            patient_dob=extract_patient_dob(lines),
            sections=extract_sections(lines),
        )
        notes.append(note)

        if verbose:
            print(f"    {note.note_id}: {len(lines)} lines, "
                  f"encounter_date={note.encounter_date}, "
                  f"sections={list(note.sections.keys())[:5]}")

    return notes
