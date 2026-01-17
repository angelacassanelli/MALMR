import csv
from pathlib import Path
from tqdm import tqdm

# Input and output directories
INPUT_DIR = Path("data/raw/pureIDS_5core")
OUTPUT_DIR = Path("data/reranking_baselines/item_features")
OUTPUT_FILE = OUTPUT_DIR / "item_category_features.tsv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    """
    Build item -> category features TSV for RankSys.
    Each row: item_id \t category_<category_name> \t 1.0
    """
    seen_asins = {}
    total_rows = 0
    total_duplicates = 0

    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"❌ No CSV files found in {INPUT_DIR}")

    print(f"📂 Found {len(csv_files)} CSV files to process.\n")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        for csv_file in csv_files:
            category = csv_file.stem.lower()
            feature_name = f"category_{category}"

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

                    # Duplicate handling
                    if parent_asin in seen_asins:
                        if seen_asins[parent_asin] != category:
                            total_duplicates += 1
                        continue

                    seen_asins[parent_asin] = category

                    # Write TSV line
                    out_f.write(f"{parent_asin}\t{feature_name}\t1.0\n")

            print(f"✅ Category '{category}' processed. Total unique ASINs so far: {len(seen_asins)}\n")

    print("🎉 Processing completed!")
    print(f"📊 Total CSV rows read: {total_rows}")
    print(f"📦 Total unique ASINs: {len(seen_asins)}")
    print(f"⚠️ Total duplicates across categories: {total_duplicates}")
    print(f"💾 Features saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
