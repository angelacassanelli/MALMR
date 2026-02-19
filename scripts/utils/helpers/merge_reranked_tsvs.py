#!/usr/bin/env python3
"""
Merge per-method reranked TSVs (q1/q2/q3/q4) into a single TSV per method.

Defaults to methods: itemknn, userknn, bprmf, multivae.
Outputs:
  - data/reranked/MALMR_<method>_user_quartiles_sampled.tsv
  - data/reranked/MALMR_<method>_user_quartiles_sampled_<prompt>.tsv (when --prompt is set)

Run:
  python3 scripts/utils/helpers/merge_reranked_tsvs.py
  python3 scripts/utils/helpers/merge_reranked_tsvs.py --methods itemknn userknn
  python3 scripts/utils/helpers/merge_reranked_tsvs.py --methods itemknn --prompt prompts_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_METHODS = ["itemknn", "userknn", "bprmf", "multivae"]
RERANKED_DIR = Path("data/reranked")
QUARTILES = ["q1", "q2", "q3", "q4"]
PROMPTS = ["prompts_v1", "prompts_v2"]


def iter_tsv_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        first = True
        for line in f:
            line = line.rstrip("\n")
            if first:
                first = False
                # skip header if present
                if line.lower().startswith("user_id\t"):
                    continue
            if not line:
                continue
            yield line


def merge_method(method: str, prompt: str | None = None) -> Path:
    prompt_suffix = f"_{prompt}" if prompt else ""
    inputs = [
        RERANKED_DIR / f"MALMR_{method}_user_quartiles_sampled_{q}{prompt_suffix}.tsv"
        for q in QUARTILES
    ]
    missing = [p for p in inputs if not p.exists()]
    if missing:
        print(f"⚠️ Missing inputs for method '{method}':")
        for p in missing:
            print(f"  - {p}")
        return RERANKED_DIR / f"MALMR_{method}_user_quartiles_sampled{prompt_suffix}.tsv"

    output = RERANKED_DIR / f"MALMR_{method}_user_quartiles_sampled{prompt_suffix}.tsv"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8", newline="") as out_f:
        out_f.write("user_id\titem_id\trank\n")
        for p in inputs:
            for row in iter_tsv_rows(p):
                out_f.write(row + "\n")

    print(f"✅ {method}: merged {len(inputs)} files -> {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge per-method reranked TSVs into a single file per method.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_METHODS,
        help="Methods to merge (default: itemknn userknn bprmf multivae).",
    )
    parser.add_argument(
        "--prompt",
        choices=PROMPTS,
        default=None,
        help="Prompt variant suffix to include in filenames (prompts_v1 or prompts_v2).",
    )
    args = parser.parse_args()

    for method in args.methods:
        merge_method(method, prompt=args.prompt)


if __name__ == "__main__":
    main()
