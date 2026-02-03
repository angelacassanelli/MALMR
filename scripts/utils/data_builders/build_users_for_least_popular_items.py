"""
Build a TSV of users recommended the N least popular items.

Run:
python3 scripts/utils/data_builders/build_users_for_least_popular_items.py \
  --recommendations data/recommendations/ItemKNN.tsv \
  --n 1000
"""

import argparse
import csv
import json
from heapq import nsmallest
from pathlib import Path

OUTPUT_PATH = Path("data/processed/users_for_least_popular_items.tsv")


def load_item_counts(path: Path) -> dict:
    with path.open("rb") as f:
        return json.loads(f.read())


def select_least_popular_items(item_counts: dict, n_items: int) -> dict:
    # Return a dict {item_id: count} for the N least popular items.
    # Ties are resolved by item_id for deterministic output.
    smallest = nsmallest(
        n_items,
        item_counts.items(),
        key=lambda kv: (kv[1], kv[0]),
    )
    return {item_id: count for item_id, count in smallest}


def iter_recommendations(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            user_id, item_id = parts[0], parts[1]
            yield user_id, item_id


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Select the N least popular items from the item count mapping and "
            "extract users who received those items in recommendations."
        )
    )
    parser.add_argument(
        "--item-count-mapping",
        type=Path,
        default=Path("data/processed/item_count_mapping.json"),
        help="Path to item_count_mapping.json",
    )
    parser.add_argument(
        "--recommendations",
        type=Path,
        required=True,
        help="Path to recommendations TSV (user_id<TAB>item_id<TAB>score).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=500,
        help="Number of least popular items to select.",
    )
    args = parser.parse_args()

    if args.n <= 0:
        raise ValueError("--n must be > 0")

    if not args.item_count_mapping.exists():
        raise FileNotFoundError(f"Missing item count mapping: {args.item_count_mapping}")

    if not args.recommendations.exists():
        raise FileNotFoundError(f"Missing recommendations file: {args.recommendations}")

    print("🚀 Starting users-for-least-popular-items build")
    print(f"📦 Item count mapping: {args.item_count_mapping}")
    print(f"📄 Recommendations file: {args.recommendations}")
    print(f"🔢 N least popular items: {args.n}")
    print(f"💾 Output: {OUTPUT_PATH}")

    item_counts = load_item_counts(args.item_count_mapping)
    print(f"✅ Loaded item counts: {len(item_counts):,} items")

    least_items = select_least_popular_items(item_counts, args.n)
    least_item_set = set(least_items.keys())
    print(f"✅ Selected least popular items: {len(least_items):,}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.writer(out_f, delimiter="\t")
        writer.writerow(["user_id", "item_id", "item_count"])
        rows_written = 0
        for user_id, item_id in iter_recommendations(args.recommendations):
            if item_id in least_item_set:
                writer.writerow([user_id, item_id, least_items[item_id]])
                rows_written += 1

    print(f"✅ Done. Rows written: {rows_written:,}")


if __name__ == "__main__":
    main()
