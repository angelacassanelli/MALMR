#!/usr/bin/env python3
"""
Merge exactly 4 quartile reranked TSVs into one TSV.

The 4 input files must:

- be valid reranked quartile outputs
- be exactly one file for each cohort stem:
  `user_quartiles_sampled_q1`, `user_quartiles_sampled_q2`,
  `user_quartiles_sampled_q3`, and `user_quartiles_sampled_q4`
- belong to the same method
- belong to the same prompt/model family
- all be of the same variant: either `accuracy` or `diversity`
- cover quartiles `q1`, `q2`, `q3`, and `q4` exactly once

The script does not auto-discover files. You must pass the 4 files explicitly.

If `--output` is omitted, the output path is derived from the input filenames:

- `MALMR_<method>_user_quartiles_sampled_<family>_accuracy.tsv`
- `MALMR_<method>_user_quartiles_sampled_<family>_diversity.tsv`

Run:
  python3 scripts/utils/helpers/merge_reranked_tsvs.py \
    data/reranked/MALMR_itemknn_user_quartiles_sampled_q1_prompts_v3_..._accuracy_20260501_120000.tsv \
    data/reranked/MALMR_itemknn_user_quartiles_sampled_q2_prompts_v3_..._accuracy_20260501_120500.tsv \
    data/reranked/MALMR_itemknn_user_quartiles_sampled_q3_prompts_v3_..._accuracy_20260501_121000.tsv \
    data/reranked/MALMR_itemknn_user_quartiles_sampled_q4_prompts_v3_..._accuracy_20260501_121500.tsv
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

QUARTILE_ORDER = ["q1", "q2", "q3", "q4"]
EXPECTED_COHORT_STEMS = [f"user_quartiles_sampled_{quartile}" for quartile in QUARTILE_ORDER]
VALID_VARIANTS = {"accuracy", "diversity"}
TIMESTAMP_TOKEN_RE = re.compile(r"^\d{8}_\d{6}(?:_\d+)?$")
QUARTILE_FILE_RE = re.compile(
    r"^MALMR_(?P<method>[a-z0-9]+)_user_quartiles_sampled_"
    r"(?P<quartile>q[1-4])_(?P<body>.+)$"
)


@dataclass(frozen=True)
class ParsedQuartileFile:
    path: Path
    method: str
    quartile: str
    cohort_stem: str
    family: str
    variant: str
    timestamp_token: str | None


def iter_tsv_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        first = True
        for line in f:
            line = line.rstrip("\n")
            if first:
                first = False
                if line.lower().startswith("user_id\t"):
                    continue
            if not line:
                continue
            yield line


def _split_optional_timestamp(body: str) -> tuple[str, str | None]:
    parts = body.rsplit("_", 2)
    if len(parts) >= 2:
        last_two = "_".join(parts[-2:])
        if TIMESTAMP_TOKEN_RE.fullmatch(last_two):
            return body[: -(len(last_two) + 1)], last_two
    if len(parts) >= 1 and TIMESTAMP_TOKEN_RE.fullmatch(parts[-1]):
        return body[: -(len(parts[-1]) + 1)], parts[-1]
    return body, None


def parse_quartile_reranked_file(path: Path) -> ParsedQuartileFile:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    if not path.is_file():
        raise ValueError(f"Input is not a file: {path}")
    if path.suffix != ".tsv":
        raise ValueError(f"Input is not a TSV file: {path}")

    match = QUARTILE_FILE_RE.fullmatch(path.stem)
    if not match:
        raise ValueError(
            "Input filename does not match the expected quartile pattern "
            f"'MALMR_<method>_user_quartiles_sampled_q[1-4]_...': {path.name}"
        )

    method = match.group("method")
    quartile = match.group("quartile")
    cohort_stem = f"user_quartiles_sampled_{quartile}"
    body = match.group("body")
    base_body, timestamp_token = _split_optional_timestamp(body)

    for variant in sorted(VALID_VARIANTS):
        variant_suffix = f"_{variant}"
        if not base_body.endswith(variant_suffix):
            continue
        family = base_body[: -len(variant_suffix)]
        if not family:
            break
        return ParsedQuartileFile(
            path=path,
            method=method,
            quartile=quartile,
            cohort_stem=cohort_stem,
            family=family,
            variant=variant,
            timestamp_token=timestamp_token,
        )

    raise ValueError(
        f"Input file is not explicitly typed as '_accuracy' or '_diversity': {path.name}"
    )


def validate_inputs(parsed_inputs: list[ParsedQuartileFile]) -> None:
    if len(parsed_inputs) != 4:
        raise ValueError(f"Expected exactly 4 input files, got {len(parsed_inputs)}.")

    cohort_stems = [parsed.cohort_stem for parsed in parsed_inputs]
    cohort_stem_set = set(cohort_stems)
    if len(cohort_stem_set) != 4:
        raise ValueError(
            "Inputs must include one file each for "
            "`user_quartiles_sampled_q1`, `user_quartiles_sampled_q2`, "
            "`user_quartiles_sampled_q3`, and `user_quartiles_sampled_q4`. "
            f"Found: {sorted(cohort_stems)}"
        )
    if cohort_stem_set != set(EXPECTED_COHORT_STEMS):
        raise ValueError(
            "Inputs must be exactly the 4 cohort stems "
            "`user_quartiles_sampled_q1`..`user_quartiles_sampled_q4`. "
            f"Found: {sorted(cohort_stem_set)}"
        )

    methods = {parsed.method for parsed in parsed_inputs}
    if len(methods) != 1:
        raise ValueError(
            f"All inputs must have the same method. Found: {sorted(methods)}"
        )

    families = {parsed.family for parsed in parsed_inputs}
    if len(families) != 1:
        raise ValueError(
            f"All inputs must have the same prompt/model family. Found: {sorted(families)}"
        )

    variants = {parsed.variant for parsed in parsed_inputs}
    if len(variants) != 1:
        raise ValueError(
            f"All inputs must have the same variant. Found: {sorted(variants)}"
        )

    quartiles = [parsed.quartile for parsed in parsed_inputs]
    quartile_set = set(quartiles)
    if len(quartile_set) != 4:
        raise ValueError(
            f"Quartiles must be unique across the 4 inputs. Found: {sorted(quartiles)}"
        )
    if quartile_set != set(QUARTILE_ORDER):
        raise ValueError(
            f"Inputs must cover exactly q1, q2, q3, and q4. Found: {sorted(quartile_set)}"
        )


def build_default_output_path(parsed_inputs: list[ParsedQuartileFile]) -> Path:
    first = parsed_inputs[0]
    return first.path.parent / (
        f"MALMR_{first.method}_user_quartiles_sampled_{first.family}_{first.variant}.tsv"
    )


def merge_inputs(input_paths: list[Path], output_path: Path | None = None) -> Path:
    parsed_inputs = [parse_quartile_reranked_file(path) for path in input_paths]
    validate_inputs(parsed_inputs)

    inputs_by_quartile = {parsed.quartile: parsed for parsed in parsed_inputs}
    ordered_inputs = [inputs_by_quartile[quartile] for quartile in QUARTILE_ORDER]

    output = output_path if output_path is not None else build_default_output_path(parsed_inputs)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8", newline="") as out_f:
        out_f.write("user_id\titem_id\trank\n")
        for parsed in ordered_inputs:
            for row in iter_tsv_rows(parsed.path):
                out_f.write(row + "\n")

    print(
        f"✅ Merged variant='{ordered_inputs[0].variant}' "
        f"family='{ordered_inputs[0].family}' "
        f"from {[parsed.path.name for parsed in ordered_inputs]} -> {output}"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge exactly 4 quartile reranked TSVs. "
            "All 4 inputs must be exactly one each for "
            "user_quartiles_sampled_q1..q4, and all 4 must be either "
            "accuracy or diversity, never mixed."
        )
    )
    parser.add_argument(
        "inputs",
        nargs=4,
        type=Path,
        help=(
            "Exactly 4 quartile reranked TSV files: one each for "
            "user_quartiles_sampled_q1, q2, q3, and q4."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output TSV path.",
    )
    args = parser.parse_args()

    merge_inputs(args.inputs, output_path=args.output)


if __name__ == "__main__":
    main()
