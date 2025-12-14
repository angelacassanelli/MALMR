import json
import pathlib
import pandas as pd
from tqdm import tqdm

# -----------------------------
# 1️⃣ Set up paths and files
# -----------------------------
metadata_path = pathlib.Path("data/raw/metadata_5core")
recommendations_path = pathlib.Path("data/recommendations/new")
output_path = pathlib.Path("data/processed")
output_path.mkdir(parents=True, exist_ok=True)  # create folder if not exists

# JSONL files to load
jsonl_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

# TSV files containing the parent_asin to consider
tsv_files = [
    "ItemKNN.tsv",
    "BPRMFBatch.tsv",
]

# Fields to keep from metadata
fields_to_keep = [
    "main_category",
    "title",
    "average_rating",
    "rating_number",
    "features",
    "description",
    "price",
    "store",
    "categories",
    "details",
    "parent_asin",
]

# -----------------------------
# 2️⃣ Load parent_asin from TSV files
# -----------------------------
print("🔄 Loading parent_asin from TSV files...")
parent_asin_set = set()

for tsv_file in tsv_files:
    tsv_path = recommendations_path / tsv_file
    # no header, use second column (index 1) as parent_asin
    df = pd.read_csv(tsv_path, sep="\t", header=None, usecols=[1])
    parent_asin_set.update(df[1].dropna().astype(str).tolist())

print(f"✅ Total unique parent_asin to include: {len(parent_asin_set)}")

# -----------------------------
# 3️⃣ Process JSONL files and write filtered JSONL
# -----------------------------
output_file = output_path / "item_metadata_store.jsonl"
count_items = 0
found_asins = set()  # tiene traccia degli ASIN trovati

with open(output_file, "w", encoding="utf-8") as out_f:
    for file_name in jsonl_files:
        file_path = metadata_path / file_name
        print(f"🔄 Processing metadata file: {file_name}")
        with open(file_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Processing {file_name}", unit="items"):
                try:
                    item = json.loads(line.strip())
                    parent_asin = item.get("parent_asin")
                    if parent_asin and parent_asin in parent_asin_set:
                        # Keep only requested fields
                        filtered_item = {k: item.get(k) for k in fields_to_keep}
                        out_f.write(json.dumps(filtered_item, ensure_ascii=False) + "\n")
                        count_items += 1
                        found_asins.add(parent_asin)
                except json.JSONDecodeError:
                    continue

print(f"\n✅ Filtered JSONL created with {count_items} items at {output_file}")

# -----------------------------
# 4️⃣ Report ASINs not found
# -----------------------------
missing_asins = parent_asin_set - found_asins
print(f"⚠️ Total missing parent_asin: {len(missing_asins)}")

if missing_asins:
    print("\n📄 Sample missing parent_asin (up to 20):")
    for asin in list(missing_asins)[:20]:
        print(f"  {asin}")

# -----------------------------
# 5️⃣ Print a sample item
# -----------------------------
if count_items > 0:
    with open(output_file, "r", encoding="utf-8") as f:
        sample_line = f.readline()
        sample_item = json.loads(sample_line)
        print("\n📦 Sample item from the filtered JSONL:")
        for k, v in sample_item.items():
            print(f"  {k}: {v}")
