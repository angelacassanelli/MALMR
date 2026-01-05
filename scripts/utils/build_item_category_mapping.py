import csv
import json
from pathlib import Path

INPUT_DIR = Path("data/raw/pureIDS_5core")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "item_category_mapping.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_existing_mapping(file_path):
    """Load existing mapping from JSON file, or return empty dict."""
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_mapping(file_path, mapping):
    """Save mapping to JSON file."""
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)

def main():
    """
    Build a global item-to-category mapping gradually from pureIDS CSV files.
    After processing each category, the mapping is updated in the global JSON.
    Duplicate parent_asins across categories are detected and warned.
    """

    # Load existing global mapping if present
    combined_mapping = load_existing_mapping(OUTPUT_FILE)
    seen_asins = combined_mapping.copy()  # track duplicates across categories

    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"❌ No CSV files found in {INPUT_DIR}")

    for csv_file in csv_files:
        category = csv_file.stem
        category_mapping = {}

        print(f"\n🔹 Processing category: {category} ({csv_file.name})")

        with open(csv_file, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if "parent_asin" not in reader.fieldnames:
                raise ValueError(f"❌ 'parent_asin' column missing in {csv_file.name}")

            for row_num, row in enumerate(reader, start=1):
                parent_asin = row.get("parent_asin", "").strip()
                if not parent_asin:
                    continue

                category_mapping[parent_asin] = category

        # Check for duplicates across categories
        duplicates = []
        for asin, cat in category_mapping.items():
            if asin in seen_asins and seen_asins[asin] != category:
                duplicates.append((asin, seen_asins[asin]))
            seen_asins[asin] = category  # update latest category

        if duplicates:
            print(f"   ⚠️ Duplicates across categories: {len(duplicates)}")
            for dup_asin, prev_cat in duplicates:
                print(f"      {dup_asin}: previously in '{prev_cat}', now in '{category}'")

        # Update global mapping
        combined_mapping.update(category_mapping)

        # Save updated mapping to JSON file
        save_mapping(OUTPUT_FILE, combined_mapping)
        print(f"   ✅ Updated global mapping saved: {OUTPUT_FILE}")
        print(f"   📦 Total items so far: {len(combined_mapping)}")

    print(f"\n✅ Processing completed. Total unique parent_asin: {len(combined_mapping)}")


if __name__ == "__main__":
    main()
