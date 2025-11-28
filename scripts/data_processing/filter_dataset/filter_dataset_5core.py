import pandas as pd
from pathlib import Path
import jsonlines
import json
from tqdm import tqdm

categories = [
    "Clothing_Shoes_and_Jewelry",
    "Electronics",
    "Health_and_Household",
    "Home_and_Kitchen",
    "Patio_Lawn_and_Garden",
    "Tools_and_Home_Improvement"
]

pure5_path = "data/raw/pureIDS_5core/{category}.csv"

reviews_in_path = "data/raw/reviews/{category}.jsonl"
meta_in_path = "data/raw/metadata/{category}.jsonl"

reviews_out_path = "data/raw/reviews_5core/{category}.jsonl"
meta_out_path = "data/raw/metadata_5core/{category}.jsonl"

for cat in categories:
    print(f"\n=== Category: {cat} ===")
    
    # --- Step 1: read valid parent_asin from pure5core ---
    core5_df = pd.read_csv(pure5_path.format(category=cat))
    valid_asins = set(core5_df['parent_asin'])
    print(f"Valid parent_ASIN: {len(valid_asins)}")
    
    # --- Step 2: filter reviews ---
    reviews_out_file = reviews_out_path.format(category=cat)
    Path(reviews_out_file).parent.mkdir(parents=True, exist_ok=True)
    
    with jsonlines.open(reviews_in_path.format(category=cat)) as reader, \
         jsonlines.open(reviews_out_file, mode='w') as writer:
        for obj in tqdm(reader, desc=f"Filtering reviews {cat}"):
            if obj.get("parent_asin") in valid_asins:
                writer.write(obj)
    
    # --- Step 3: filter metadata ---
    meta_out_file = meta_out_path.format(category=cat)
    Path(meta_out_file).parent.mkdir(parents=True, exist_ok=True)
    
    with open(meta_in_path.format(category=cat), "r", encoding="utf-8") as fin, \
         open(meta_out_file, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc=f"Filtering metadata {cat}", unit="lines"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("parent_asin") in valid_asins:
                    fout.write(json.dumps(obj) + "\n")
            except json.JSONDecodeError:
                # malformed line → skip
                continue

print("\n=== Processing completed ===")
