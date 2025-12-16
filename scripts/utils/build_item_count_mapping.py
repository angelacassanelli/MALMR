import csv
import json
from pathlib import Path
from collections import Counter
from time import time

INPUT_DIR = Path("data/raw/pureIDS_5core")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "item_count_mapping.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

item_counter = Counter()
total_rows = 0
skipped_rows = 0

csv_files = sorted(INPUT_DIR.glob("*.csv"))
if not csv_files:
    raise RuntimeError(f"❌ No CSV files found in {INPUT_DIR}")

print(f"\n🗂️ Found {len(csv_files)} CSV files in {INPUT_DIR}")
start_time = time()

for idx, csv_path in enumerate(csv_files, start=1):
    file_start = time()
    rows_in_file = 0
    new_items_before = len(item_counter)

    print(f"\n📄 [{idx}/{len(csv_files)}] Processing {csv_path.name}")

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)  # skip header row

        for row_num, row in enumerate(reader, start=1):
            if len(row) < 4:
                skipped_rows += 1
                if skipped_rows < 5:
                    print(f"⚠️ Skipping malformed row {row_num}: {row}")
                continue

            parent_asin = row[1]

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
        f"   🔸 rows processed: {rows_in_file:,}\n"
        f"   🆕 new items in this file: {new_items:,}\n"
        f"   📦 total unique items so far: {new_items_after:,}\n"
        f"   ⏱️ file time: {elapsed:.2f}s"
    )

total_time = time() - start_time

print("\n" + "=" * 60)
print("✅ PROCESSING COMPLETED")
print("=" * 60)
print(f"📊 Total interactions processed: {total_rows:,}")
print(f"📦 Total unique items: {len(item_counter):,}")
print(f"⚠️ Skipped rows: {skipped_rows:,}")
print(f"⏱️ Total time: {total_time:.2f}s")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(item_counter, f, indent=2)

print(f"\n💾 Saved item count mapping to:\n   {OUTPUT_FILE}")
