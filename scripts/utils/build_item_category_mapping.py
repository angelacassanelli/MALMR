import csv
import json
from pathlib import Path

INPUT_DIR = Path("data/raw/pureIDS_5core")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

combined_mapping = {}
seen_asins = {}

for csv_file in INPUT_DIR.glob("*.csv"):
    category = csv_file.stem  # nome file senza estensione come categoria
    file_mapping = {}

    print(f"\n🔹 Processing file: {csv_file.name} as category '{category}'")

    with open(csv_file, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        parent_asins = [row["parent_asin"] for row in reader]

    print(f"   Input parent_asin count: {len(parent_asins)}")
    unique_parent_asins = set(parent_asins)
    print(f"   Unique parent_asin count: {len(unique_parent_asins)}")

    # Controllo duplicati
    duplicates = []
    for asin in unique_parent_asins:
        if asin in seen_asins:
            duplicates.append((asin, seen_asins[asin]))
        seen_asins[asin] = category
        file_mapping[asin] = category

    if duplicates:
        print(f"   ⚠️ Duplicates found (will overwrite with current category): {len(duplicates)}")
        for dup_asin, prev_category in duplicates:
            print(f"      {dup_asin}: previously in '{prev_category}', now in '{category}'")

    # Salvataggio JSON per il singolo file
    output_file = OUTPUT_DIR / f"{category}_mapping.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(file_mapping, f, indent=2)
    print(f"   ✅ JSON saved: {output_file.name}")

    # Aggiorna mapping combinato
    combined_mapping.update(file_mapping)

# Salvataggio JSON combinato
combined_file = OUTPUT_DIR / "item_category_mapping.json"
with open(combined_file, "w", encoding="utf-8") as f:
    json.dump(combined_mapping, f, indent=2)

print(f"\n✅ Combined JSON saved: {combined_file.name}")
print(f"Total parent_asin processed: {len(combined_mapping)}")
