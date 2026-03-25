"""
Build users who received at least one recommendation among least-popular recommended items.

Least-popular items are defined as the bottom 3% among items that actually
appear in the chosen recommendations file, ranked by item_count_mapping
(train popularity).

Outputs:
  - data/processed/users_with_least_popular_recommendations_<backbone_file_stem>.tsv
  - data/processed/least_popular_items_for_recommendations_<backbone_file_stem>.tsv

Run:
  python3 scripts/utils/data_builders/build_users_with_least_popular_recommendations.py \
    --backbone-file ItemKNN_200.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from heapq import nsmallest
from pathlib import Path

LEAST_POPULAR_FRACTION = 0.03

DATA_PROCESSED = Path("data/processed")
DATA_RECOMMENDATIONS = Path("data/recommendations")

ITEM_COUNT_MAPPING = DATA_PROCESSED / "item_count_mapping.json"
LEAST_ITEMS_OUTPUT_PREFIX = DATA_PROCESSED / "least_popular_items_for_recommendations_"
USERS_OUTPUT_PREFIX = DATA_PROCESSED / "users_with_least_popular_recommendations_"


def load_item_counts(path: Path) -> dict[str, int]:
    with path.open("rb") as f:
        return json.loads(f.read())


def resolve_backbone_file_path(value: str) -> Path:
    raw = Path(value)
    candidates = [raw, DATA_RECOMMENDATIONS / raw.name]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing backbone file: {value}")


def select_least_popular_items_from_recommendations(
    rec_items: set[str], item_counts: dict[str, int], fraction: float
) -> dict[str, int]:
    # Keep only recommended items that exist in the train-popularity mapping.
    candidates = [(item_id, item_counts[item_id]) for item_id in rec_items if item_id in item_counts]
    if not candidates:
        return {}

    n_items = max(1, math.ceil(len(candidates) * fraction))
    smallest = nsmallest(
        n_items,
        candidates,
        key=lambda kv: (kv[1], kv[0]),
    )
    return {item_id: count for item_id, count in smallest}


def iter_recommendations(path: Path):
    with path.open("r", encoding="utf-8") as f:
        first_line = f.readline().rstrip("\n")
        if first_line:
            parts = first_line.split("\t")
            # Skip header if present.
            if not (parts and parts[0] == "user_id"):
                if len(parts) >= 2:
                    yield parts[0], parts[1]
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            yield parts[0], parts[1]


def collect_recommended_items(path: Path) -> set[str]:
    items = set()
    for _, item_id in iter_recommendations(path):
        items.add(item_id)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract users who received recommendations from the least-popular "
            "3% train items."
        )
    )
    parser.add_argument(
        "--backbone-file",
        required=True,
        help="Recommendation file path/name (e.g. ItemKNN_200.tsv).",
    )
    parser.add_argument(
        "--output-stem",
        default=None,
        help="Optional output stem. Defaults to the backbone filename without extension.",
    )
    parser.add_argument(
        "--item-count-mapping",
        type=Path,
        default=ITEM_COUNT_MAPPING,
        help="Path to item_count_mapping.json (train popularity).",
    )
    args = parser.parse_args()

    rec_path = resolve_backbone_file_path(args.backbone_file)
    output_stem = args.output_stem or rec_path.stem
    users_output = Path(f"{USERS_OUTPUT_PREFIX}{output_stem}.tsv")
    least_items_output = Path(f"{LEAST_ITEMS_OUTPUT_PREFIX}{output_stem}.tsv")

    if not args.item_count_mapping.exists():
        raise FileNotFoundError(f"Missing item count mapping: {args.item_count_mapping}")
    if not rec_path.exists():
        raise FileNotFoundError(f"Missing recommendations file: {rec_path}")

    print("🚀 Starting users-with-least-popular-recommendations build")
    print(f"📦 Item count mapping: {args.item_count_mapping}")
    print(f"📄 Recommendations: {rec_path}")
    print(f"🏷️ Output stem: {output_stem}")
    print(f"🔢 Least-popular fraction: {LEAST_POPULAR_FRACTION:.2%}")
    print(f"💾 Users output: {users_output}")
    print(f"💾 Least popular items output: {least_items_output}")

    item_counts = load_item_counts(args.item_count_mapping)
    rec_items = collect_recommended_items(rec_path)
    least_items = select_least_popular_items_from_recommendations(
        rec_items, item_counts, LEAST_POPULAR_FRACTION
    )
    least_item_set = set(least_items.keys())

    print(f"✅ Loaded item counts: {len(item_counts):,}")
    print(f"✅ Unique items in recommendations: {len(rec_items):,}")
    print(f"✅ Selected least-popular recommended items: {len(least_items):,}")

    if not least_items:
        raise ValueError(
            "No recommended items matched item_count_mapping; cannot build least-popular set."
        )

    users_output.parent.mkdir(parents=True, exist_ok=True)

    with least_items_output.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.writer(out_f, delimiter="\t")
        writer.writerow(["item_id", "item_count"])
        for item_id, count in least_items.items():
            writer.writerow([item_id, count])

    # Keep the first matching recommendation per user.
    seen_users = set()
    rows = []
    for user_id, item_id in iter_recommendations(rec_path):
        if item_id not in least_item_set:
            continue
        if user_id in seen_users:
            continue
        seen_users.add(user_id)
        rows.append((user_id, item_id, least_items[item_id]))

    with users_output.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.writer(out_f, delimiter="\t")
        writer.writerow(["user_id", "item_id", "item_count"])
        writer.writerows(rows)

    print(f"✅ Done. Users written: {len(rows):,}")


if __name__ == "__main__":
    main()
