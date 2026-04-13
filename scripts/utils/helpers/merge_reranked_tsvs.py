#!/usr/bin/env python3
"""
Merge per-method reranked TSVs (q1/q2/q3/q4) into a single TSV per method.

Defaults to methods: itemknn and userknn.
Outputs:
  - data/reranked/MALMR_<method>_user_quartiles_sampled[ _<prompt>][ _<run_suffix>].tsv

Run:
  python3 scripts/utils/helpers/merge_reranked_tsvs.py
  python3 scripts/utils/helpers/merge_reranked_tsvs.py --methods itemknn userknn
  python3 scripts/utils/helpers/merge_reranked_tsvs.py --methods itemknn --prompt prompts_v3
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_METHODS = ["itemknn", "userknn"]
RERANKED_DIR = Path("data/reranked")
QUARTILES = ["q1", "q2", "q3", "q4"]
DEFAULT_PROMPT = "prompts_v3"
PROMPTS = ["prompts_v1", "prompts_v2", "prompts_v3"]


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


def resolve_quartile_inputs(method: str, quartile: str, prompt: str | None = None) -> dict[str, Path]:
    prompt_suffix = f"_{prompt}" if prompt else ""
    base_stem = f"MALMR_{method}_user_quartiles_sampled_{quartile}{prompt_suffix}"
    resolved_by_suffix: dict[str, Path] = {}

    exact = RERANKED_DIR / f"{base_stem}.tsv"
    if exact.exists():
        resolved_by_suffix[""] = exact

    for match in sorted(
        p for p in RERANKED_DIR.glob(f"{base_stem}_*.tsv")
        if p.is_file() and not p.name.endswith("_error_counts.tsv")
    ):
        resolved_by_suffix[match.stem[len(base_stem):]] = match

    if not resolved_by_suffix:
        raise FileNotFoundError(f"Missing quartile input matching: {RERANKED_DIR / (base_stem + '*.tsv')}")
    return resolved_by_suffix


def merge_method(method: str, prompt: str | None = None) -> list[Path]:
    prompt_suffix = f"_{prompt}" if prompt else ""
    quartile_inputs: dict[str, dict[str, Path]] = {}
    missing_messages = []

    for quartile in QUARTILES:
        try:
            quartile_inputs[quartile] = resolve_quartile_inputs(method, quartile, prompt=prompt)
        except FileNotFoundError as exc:
            missing_messages.append(str(exc))

    if missing_messages:
        print(f"⚠️ Missing inputs for method '{method}':")
        for message in missing_messages:
            print(f"  - {message}")
        return []

    variant_sets = [set(inputs_by_suffix) for inputs_by_suffix in quartile_inputs.values()]
    common_variant_suffixes = set.intersection(*variant_sets)
    if not common_variant_suffixes:
        available = {quartile: sorted(inputs_by_suffix) for quartile, inputs_by_suffix in quartile_inputs.items()}
        raise ValueError(
            f"Quartile inputs for method '{method}' do not share a common output suffix: {available}"
        )

    all_variant_suffixes = set.union(*variant_sets)
    missing_by_quartile = {
        quartile: sorted(all_variant_suffixes - set(inputs_by_suffix))
        for quartile, inputs_by_suffix in quartile_inputs.items()
        if all_variant_suffixes - set(inputs_by_suffix)
    }
    if missing_by_quartile:
        print(f"⚠️ Skipping non-common variants for method '{method}': {missing_by_quartile}")

    outputs: list[Path] = []
    for output_variant_suffix in sorted(common_variant_suffixes):
        output = RERANKED_DIR / f"MALMR_{method}_user_quartiles_sampled{prompt_suffix}{output_variant_suffix}.tsv"
        output.parent.mkdir(parents=True, exist_ok=True)

        with output.open("w", encoding="utf-8", newline="") as out_f:
            out_f.write("user_id\titem_id\trank\n")
            for quartile in QUARTILES:
                input_path = quartile_inputs[quartile][output_variant_suffix]
                for row in iter_tsv_rows(input_path):
                    out_f.write(row + "\n")

        print(f"✅ {method}: merged {len(QUARTILES)} files -> {output}")
        outputs.append(output)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge per-method reranked TSVs into a single file per method.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_METHODS,
        help="Methods to merge (default: itemknn and userknn).",
    )
    parser.add_argument(
        "--prompt",
        choices=PROMPTS,
        default=DEFAULT_PROMPT,
        help="Prompt variant suffix to include in filenames (defaults to prompts_v3).",
    )
    args = parser.parse_args()

    for method in args.methods:
        merge_method(method, prompt=args.prompt)


if __name__ == "__main__":
    main()
