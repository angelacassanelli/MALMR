import csv
import orjson
from pathlib import Path
from tqdm import tqdm

# Input and output directories
INPUT_DIR = Path("data/raw/pureIDS_5core")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "item_category_mapping.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_mapping_json(file_path, mapping):
    """
    Save the mapping in JSON format as a single object:
    { "parent_asin1": "category1", "parent_asin2": "category2", ... }
    """
    with open(file_path, "wb") as f:
        f.write(orjson.dumps(mapping))


def main():
    """
    Build a global parent_asin -> category mapping from CSV files.
    Detect duplicates across categories and log summary.
    """
    combined_mapping = {}  # global mapping
    seen_asins = {}        # track duplicates across categories
    total_duplicates = 0
    total_rows = 0

    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"❌ No CSV files found in {INPUT_DIR}")

    print(f"📂 Found {len(csv_files)} CSV files to process.\n")

    for csv_file in csv_files:
        category = csv_file.stem
        category_mapping = {}

        print(f"🔹 Processing category: {category} ({csv_file.name})")

        with open(csv_file, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if "parent_asin" not in reader.fieldnames:
                raise ValueError(f"❌ 'parent_asin' column missing in {csv_file.name}")

            rows = list(reader)
            for row in tqdm(rows, desc=f"⏳ Reading rows from {csv_file.name}", unit="row"):
                total_rows += 1
                parent_asin = row.get("parent_asin", "").strip()
                if not parent_asin:
                    continue
                category_mapping[parent_asin] = category

        # Check for duplicates across categories
        duplicates = []
        for asin, cat in category_mapping.items():
            if asin in seen_asins and seen_asins[asin] != category:
                duplicates.append((asin, seen_asins[asin]))
                total_duplicates += 1
            seen_asins[asin] = category

        if duplicates:
            print(f"⚠️ Found {len(duplicates)} duplicates in this category")

        # Update global mapping
        combined_mapping.update(category_mapping)
        print(f"✅ Category '{category}' processed. Total unique ASINs so far: {len(combined_mapping)}\n")

    # Save final mapping to JSON
    save_mapping_json(OUTPUT_FILE, combined_mapping)

    print("🎉 Processing completed!")
    print(f"📊 Total CSV rows read: {total_rows}")
    print(f"📦 Total unique ASINs: {len(combined_mapping)}")
    print(f"⚠️ Total duplicates across categories: {total_duplicates}")
    print(f"💾 Mapping saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
