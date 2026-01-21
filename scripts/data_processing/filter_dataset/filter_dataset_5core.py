import pandas as pd
from pathlib import Path
import jsonlines
import json
from tqdm import tqdm

"""
Script to filter Amazon Reviews and Metadata according to 5-core pure IDs.

Purpose:
--------
For each category, filter reviews and metadata so that only users and items
present in the 5-core pure IDs CSV are kept.

Features:
---------
- Logs progress with informative messages in English.
- Uses emojis for clarity.
- Ensures directories are created automatically.
- Skips malformed metadata lines safely.

Categories:
-----------
- Clothing_Shoes_and_Jewelry
- Electronics
- Health_and_Household
- Home_and_Kitchen
- Patio_Lawn_and_Garden
- Tools_and_Home_Improvement

Input / Output:
---------------
- Pure IDs CSV: data/raw/pureIDS_5core/{category}.csv
- Raw reviews: data/raw/reviews/{category}.jsonl
- Raw metadata: data/raw/metadata/{category}.jsonl
- Filtered reviews output: data/raw/reviews_5core/{category}.jsonl
- Filtered metadata output: data/raw/metadata_5core/{category}.jsonl
"""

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
    print(f"\n🔹 Processing Category: {cat}")
    
    # --- Step 1: Read valid parent_asin and users from pure5core ---
    core5_df = pd.read_csv(pure5_path.format(category=cat))
    valid_asins = set(core5_df['parent_asin'])
    valid_users = set(core5_df['user_id'])
    print(f"✅ Found {len(valid_asins)} valid items and {len(valid_users)} valid users")
    
    # --- Step 2: Filter reviews ---
    reviews_out_file = reviews_out_path.format(category=cat)
    Path(reviews_out_file).parent.mkdir(parents=True, exist_ok=True)
    print(f"📄 Filtering reviews and writing to: {reviews_out_file}")
    
    with jsonlines.open(reviews_in_path.format(category=cat)) as reader, \
         jsonlines.open(reviews_out_file, mode='w') as writer:
        for obj in tqdm(reader, desc=f"📝 Filtering reviews for {cat}", unit="reviews"):
            if obj.get("parent_asin") in valid_asins and obj.get("user_id") in valid_users:
                writer.write(obj)
    print(f"✅ Finished filtering reviews for {cat}")
    
    # --- Step 3: Filter metadata ---
    meta_out_file = meta_out_path.format(category=cat)
    Path(meta_out_file).parent.mkdir(parents=True, exist_ok=True)
    print(f"📁 Filtering metadata and writing to: {meta_out_file}")
    
    with open(meta_in_path.format(category=cat), "r", encoding="utf-8") as fin, \
         open(meta_out_file, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc=f"🗂️ Filtering metadata for {cat}", unit="lines"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("parent_asin") in valid_asins:
                    fout.write(json.dumps(obj) + "\n")
            except json.JSONDecodeError:
                # Malformed line → skip
                print(f"⚠️ Skipping malformed metadata line in category {cat}")
                continue

    print(f"✅ Finished filtering metadata for {cat}")

print("\n🎉 All categories processed successfully! 🎉")
