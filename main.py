"""
Clinical Condition Extraction Pipeline
=======================================
Architecture:
  (B) Cascaded extraction    — local per-note extraction → global reconciliation
  (A) Stateful sequential    — state_t+1 = merge(state_t, extract(note_t))
  (C) Temporal reduction     — status/onset as reductions over ordered mention sequence
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from pipeline.loader import load_patient_notes
from pipeline.extractor import LocalExtractor
from pipeline.llm import get_token_usage
from pipeline.reconciler import Reconciler
from pipeline.writer import write_output


def parse_args():
    parser = argparse.ArgumentParser(
        description="Clinical condition extraction pipeline"
    )
    parser.add_argument("--data-dir", required=True, help="Path to data directory")
    parser.add_argument("--patient-list", required=True, help="Path to JSON file with patient IDs")
    parser.add_argument("--output-dir", required=True, help="Path to output directory")
    parser.add_argument("--taxonomy", default=None, help="Path to taxonomy.json (auto-discovered if not set)")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature (default: 0.0)")
    parser.add_argument("--confidence-threshold", type=float, default=0.6,
                        help="Confidence threshold below which a second verification LLM call is made (default: 0.6)")
    parser.add_argument("--ensemble", action="store_true",
                        help="Run two-prompt ensemble for self-consistency checking")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    parser.add_argument("--debug", action="store_true",
                        help="Print full prompts sent to the LLM before each call")
    return parser.parse_args()


def discover_taxonomy(data_dir: Path) -> Path:
    """Walk up from data_dir to find taxonomy.json"""
    candidates = [
        data_dir / "taxonomy.json",
        data_dir.parent / "taxonomy.json",
        Path("taxonomy.json"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "taxonomy.json not found. Pass --taxonomy explicitly."
    )


def main():
    args = parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.patient_list) as f:
        patient_ids = json.load(f)

    taxonomy_path = Path(args.taxonomy) if args.taxonomy else discover_taxonomy(data_dir)
    with open(taxonomy_path) as f:
        taxonomy = json.load(f)

    if args.verbose:
        print(f"Loaded taxonomy from {taxonomy_path}")
        print(f"Processing {len(patient_ids)} patients: {patient_ids}")

    # LLM config from environment
    llm_config = {
        "api_key": os.environ.get("OPENAI_API_KEY", ""),
        "base_url": os.environ.get("OPENAI_BASE_URL") or None,
        "model": os.environ.get("OPENAI_MODEL", ""),
        "temperature": args.temperature,
    }

    extractor = LocalExtractor(
        llm_config, taxonomy,
        verbose=args.verbose, debug=args.debug,
    )
    reconciler = Reconciler(
        llm_config,
        taxonomy,
        confidence_threshold=args.confidence_threshold,
        ensemble=args.ensemble,
        verbose=args.verbose,
        debug=args.debug,
    )

    for idx, patient_id in enumerate(patient_ids, 1):
        patient_dir = data_dir / patient_id
        if not patient_dir.exists():
            print(f"[WARN] {patient_id} directory not found, skipping.", file=sys.stderr)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"Patient {idx}/{len(patient_ids)}: {patient_id}", flush=True)
        print(f"{'='*60}", flush=True)

        if args.verbose:
            print(f"Processing {patient_id}")

        # Load notes in chronological order
        notes = load_patient_notes(patient_dir, verbose=args.verbose)

        if not notes:
            print(f"[WARN] No notes found for {patient_id}", file=sys.stderr)
            continue

        print(f"  Loaded {len(notes)} notes", flush=True)

        # (A+B) Stateful sequential local extraction
        # state_t+1 = merge(state_t, extract(note_t))
        t0 = time.time()
        patient_state = extractor.extract_stateful(notes)
        extraction_time = time.time() - t0
        print(
            f"  Extraction done in {extraction_time:.1f}s"
            f" — {len(patient_state.all_mentions)} total mentions",
            flush=True,
        )

        # (B+C) Global reconciliation + temporal reduction
        conditions = reconciler.reconcile(patient_state, patient_id)

        out_path = output_dir / f"{patient_id}.json"
        write_output(patient_id, conditions, out_path)

        usage = get_token_usage()
        print(
            f"  Done: {len(conditions)} conditions → {out_path}"
            f"  (cumulative: {usage['total_tokens']:,} tokens)",
            flush=True,
        )

    print(f"\nDone. Outputs written to {output_dir}")


if __name__ == "__main__":
    main()
