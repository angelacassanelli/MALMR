import csv
import orjson
from pathlib import Path
from collections import Counter
from time import time
from tqdm import tqdm

# Input and output directories
INPUT_DIR = Path("data/raw/pureIDS_5core")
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
    Build a global item count mapping from raw interaction CSVs.
    Each CSV represents user-item interactions for a category.
    The script counts occurrences of each `parent_asin` across all CSVs
    and saves the result as a JSON file.
    """
    item_counter = Counter()
    total_rows = 0
    skipped_rows = 0

    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"❌ No CSV files found in {INPUT_DIR}")

    print(f"\n📂 Found {len(csv_files)} CSV files in {INPUT_DIR}")
    start_time = time()

    for idx, csv_path in enumerate(csv_files, start=1):
        file_start = time()
        rows_in_file = 0
        new_items_before = len(item_counter)

        print(f"\n📄 [{idx}/{len(csv_files)}] Processing {csv_path.name}")

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            if "parent_asin" not in reader.fieldnames:
                raise ValueError(f"❌ 'parent_asin' column missing in {csv_path.name}")

            rows = list(reader)
            for row in tqdm(rows, desc=f"⏳ Reading rows from {csv_path.name}", unit="row"):
                parent_asin = row.get("parent_asin")
                if not parent_asin:
                    skipped_rows += 1
                    continue
                item_counter[parent_asin] += 1
                total_rows += 1
                rows_in_file += 1

        new_items_after = len(item_counter)
        new_items = new_items_after - new_items_before
        elapsed = time() - file_start

        print(
            f"   🔹 Rows processed: {rows_in_file:,}\n"
            f"   🆕 New items in this file: {new_items:,}\n"
            f"   📦 Total unique items so far: {new_items_after:,}\n"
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

    # Save mapping to JSON
    save_mapping_json(OUTPUT_FILE_JSON, item_counter)
    print(f"\n💾 Saved JSON item count mapping to:\n   {OUTPUT_FILE_JSON}")


if __name__ == "__main__":
    main()
