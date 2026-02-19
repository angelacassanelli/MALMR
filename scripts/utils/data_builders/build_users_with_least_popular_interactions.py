"""
Build a TSV of users in the test set who have interacted with at least one item
among the N least popular items from item_count_mapping.

Run:
python3 scripts/utils/data_builders/build_users_with_least_popular_interactions.py \
  --n 100
"""

import argparse
import csv
import json
from heapq import nsmallest
from pathlib import Path

OUTPUT_PATH_PREFIX = "data/processed/users_with_least_popular_interactions_n"
LEAST_ITEMS_PATH_PREFIX = "data/processed/least_popular_items_"
ITEM_COUNT_MAPPING = Path("data/processed/item_count_mapping.json")
USER_ITEM_RATINGS_TEST = Path("data/recommendations/user_item_ratings_test.tsv")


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


def iter_user_item_ratings(path: Path):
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
            "extract users who have those items in user_item_ratings_test."
        )
    )
    parser.add_argument(
        "--item-count-mapping",
        type=Path,
        default=ITEM_COUNT_MAPPING,
        help="Path to item_count_mapping.json",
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

    if not USER_ITEM_RATINGS_TEST.exists():
        raise FileNotFoundError(f"Missing user item ratings test file: {USER_ITEM_RATINGS_TEST}")

    print("🚀 Starting users-with-least-popular-interactions build")
    print(f"📦 Item count mapping: {args.item_count_mapping}")
    print(f"📄 User item ratings (test): {USER_ITEM_RATINGS_TEST}")
    print(f"🔢 N least popular items: {args.n}")
    output_path = Path(f"{OUTPUT_PATH_PREFIX}{args.n}.tsv")
    least_items_path = Path(f"{LEAST_ITEMS_PATH_PREFIX}{args.n}.tsv")
    print(f"💾 Output: {output_path}")
    print(f"💾 Least popular items: {least_items_path}")

    item_counts = load_item_counts(args.item_count_mapping)
    print(f"✅ Loaded item counts: {len(item_counts):,} items")

    least_items = select_least_popular_items(item_counts, args.n)
    least_item_set = set(least_items.keys())
    print(f"✅ Selected least popular items: {len(least_items):,}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with least_items_path.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.writer(out_f, delimiter="\t")
        writer.writerow(["item_id", "item_count"])
        for item_id, count in least_items.items():
            writer.writerow([item_id, count])

    rows = []
    for user_id, item_id in iter_user_item_ratings(USER_ITEM_RATINGS_TEST):
        if item_id in least_item_set:
            rows.append((user_id, item_id, least_items[item_id]))

    rows.sort(key=lambda r: (-r[2], r[0], r[1]))

    # Deduplicate users after selection: keep the first occurrence per user
    # (highest item_count due to sort order).
    deduped_rows = []
    seen_users = set()
    for row in rows:
        user_id = row[0]
        if user_id in seen_users:
            continue
        seen_users.add(user_id)
        deduped_rows.append(row)

    with output_path.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.writer(out_f, delimiter="\t")
        writer.writerow(["user_id", "item_id", "item_count"])
        writer.writerows(deduped_rows)
        rows_written = len(deduped_rows)

    print(f"✅ Done. Rows written: {rows_written:,}")


if __name__ == "__main__":
    main()
