import orjson
from pathlib import Path
from collections import Counter
from time import time
from tqdm import tqdm

# Input file (user_id<TAB>item_id<TAB>rating)
INPUT_FILE = Path("data/recommendations/user_item_ratings_train.tsv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE_JSON = OUTPUT_DIR / "item_count_mapping.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_mapping_json(file_path, mapping):
    """
    Save the item count mapping in JSON format as a single object:
    { "asin1": count1, "asin2": count2, ... }
    """
    with open(file_path, "wb") as f:
        f.write(orjson.dumps(mapping))


def main():
    """
    Build an item count mapping from the train TSV.
    The input is expected as: user_id<TAB>item_id<TAB>rating (no header).
    The script counts interactions per item_id across the whole train set,
    covers all unique items in the train data, sorts the mapping by count (desc),
    and saves the result as JSON.
    """
    item_counter = Counter()
    total_rows = 0
    skipped_rows = 0

    if not INPUT_FILE.exists():
        raise RuntimeError(f"❌ Input file not found: {INPUT_FILE}")

    start_time = time()
    file_start = time()
    rows_in_file = 0

    print(f"\n📄 Processing {INPUT_FILE}")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"⏳ Reading rows from {INPUT_FILE.name}", unit="row"):
            line = line.rstrip("\n")
            if not line:
                skipped_rows += 1
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                skipped_rows += 1
                continue
            item_id = parts[1]
            if not item_id:
                skipped_rows += 1
                continue
            item_counter[item_id] += 1
            total_rows += 1
            rows_in_file += 1

    new_items_after = len(item_counter)
    elapsed = time() - file_start

    print(
        f"   🔹 Rows processed: {rows_in_file:,}\n"
        f"   📦 Total unique items: {new_items_after:,}\n"
        f"   ⏱️ File time: {elapsed:.2f}s"
    )

    total_time = time() - start_time

    print("\n" + "=" * 60)
    print("✅ PROCESSING COMPLETED")
    print("=" * 60)
    print(f"📊 Total interactions processed: {total_rows:,}")
    print(f"📦 Total unique items: {len(item_counter):,}")
    print(f"⚠️ Skipped rows: {skipped_rows:,}")
    print(f"⏱️ Total time: {total_time:.2f}s")

    min_count = min(item_counter.values()) if item_counter else 0
    max_count = max(item_counter.values()) if item_counter else 0
    print(f"🔻 Min count: {min_count}")
    print(f"🔺 Max count: {max_count}")

    # Sort by count (descending), then item_id for deterministic output
    sorted_mapping = dict(
        sorted(item_counter.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    # Save mapping to JSON
    save_mapping_json(OUTPUT_FILE_JSON, sorted_mapping)
    print(f"\n💾 Saved JSON item count mapping to: {OUTPUT_FILE_JSON}")


if __name__ == "__main__":
    main()
