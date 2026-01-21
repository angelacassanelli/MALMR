import csv
import json
from pathlib import Path
from tqdm import tqdm  

"""
This script performs a comprehensive check of the dataset for both items and users. 
It counts the number of unique items and unique users across multiple sources and verifies 
the alphabetical order of user IDs in the processed user profile files.

Specifically, it does the following:

1. Unique Items:
   - Counts unique items in the raw pureIDs files (pure IDS data).
   - Counts unique items in the raw metadata JSONL files.
   - Counts unique items in the processed item category mapping JSON.
   - Counts unique items in the processed item count mapping JSON.
   - Counts unique items in the processed items metadata JSONL.

2. Unique Users:
   - Counts unique users in raw reviews JSONL files.
   - Counts unique users in the global users profiles JSONL.
   - Counts unique users in per-category users profiles JSONL files.
   - Verifies that user IDs are sorted in alphabetical order in each JSONL file.

The script uses tqdm to show progress bars for large files and prints a summary of counts.
"""


# PATH CONFIGURATION
RAW_IDS_DIR = Path("data/raw/pureIDS_5core")
RAW_METADATA_DIR = Path("data/raw/metadata_5core")
RAW_REVIEWS_DIR = Path("data/raw/reviews_5core")

ITEM_CATEGORY_MAPPING_FILE = Path("data/processed/item_category_mapping.json")
ITEM_COUNT_MAPPING_FILE = Path("data/processed/item_count_mapping.json")
ITEMS_METADATA_FILE = Path("data/processed/items_metadata.jsonl")
USERS_PROFILES_FILE = Path("data/processed/users_profiles.jsonl")

USERS_PROFILES_PER_CATEGORY_DIR = Path("data/processed/users_profiles_per_category")


# UNIQUE ITEMS FUNCTIONS
def unique_items_in_raw_csvs(csv_dir):
    """Count unique items in all CSV files in a directory with progress bars."""
    unique_items = set()
    total_rows = 0
    csv_files = list(csv_dir.glob("*.csv"))

    for csv_file in tqdm(csv_files, desc="Processing raw CSVs"):
        with open(csv_file, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if "parent_asin" not in reader.fieldnames:
                continue
            for row in tqdm(reader, desc=f"Reading {csv_file.name}", leave=False):
                total_rows += 1
                asin = row.get("parent_asin", "").strip()
                if asin:
                    unique_items.add(asin)
    print(f"📦 Raw pureIDs ({csv_dir}): {len(unique_items)} unique items in {total_rows} rows")
    return unique_items


def unique_items_in_json(file_path):
    """Count unique items in a JSON mapping file (item_category_mapping or item_count_mapping)."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        items = set(data.keys())
    else:
        raise ValueError(f"Unsupported format for {file_path}")
    print(f"📦 {file_path}: {len(items)} unique items")
    return items


def unique_items_in_jsonl(file_path, key="parent_asin"):
    """Count unique items in a JSONL file with progress bar."""
    unique_items = set()
    total_lines = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {file_path.name}"):
            total_lines += 1
            obj = json.loads(line)
            value = obj.get(key, "").strip()
            if value:
                unique_items.add(value)
    print(f"📊 {file_path}: {len(unique_items)} unique items in {total_lines} lines")
    return unique_items


def unique_items_in_raw_metadata_dir(metadata_dir, key="asin"):
    """Count unique items across all JSONL files in a directory (raw metadata) with progress bars."""
    unique_items = set()
    metadata_files = list(metadata_dir.glob("*.jsonl"))

    for file in tqdm(metadata_files, desc="Processing raw metadata files"):
        with open(file, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Reading {file.name}", leave=False):
                obj = json.loads(line)
                asin = obj.get(key, "").strip()
                if asin:
                    unique_items.add(asin)
    print(f"📦 Raw metadata ({metadata_dir}): {len(unique_items)} unique items")
    return unique_items


# UNIQUE USERS FUNCTIONS
def unique_users_in_jsonl(file_path, key="user_id", check_order=True):
    """Count unique users in a JSONL file and optionally check alphabetical order."""
    unique_users = set()
    all_users = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading users from {file_path.name}"):
            obj = json.loads(line)
            uid = obj.get(key, "").strip()
            if uid:
                unique_users.add(uid)
                all_users.append(uid)

    if check_order:
        if all_users != sorted(all_users):
            print(f"⚠️ Users in {file_path} are NOT in alphabetical order")
        else:
            print(f"✅ Users in {file_path} are in alphabetical order")

    print(f"📊 {file_path}: {len(unique_users)} unique users")
    return unique_users


def unique_users_in_directory(directory, key="user_id"):
    """Count unique users across all JSONL files in a directory (per category) and verify order."""
    global_users = set()
    files = list(directory.glob("*.jsonl"))
    for file in tqdm(files, desc="Processing user profiles per category"):
        users = unique_users_in_jsonl(file, key=key, check_order=True)
        global_users.update(users)
    print(f"📦 Total unique users across all categories in {directory}: {len(global_users)}")
    return global_users


def unique_users_in_reviews_dir(reviews_dir, key="reviewerID"):
    """Count unique users across all JSONL review files with progress bars."""
    unique_users = set()
    review_files = list(reviews_dir.glob("*.jsonl"))

    for file in tqdm(review_files, desc="Processing raw review files"):
        with open(file, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Reading {file.name}", leave=False):
                obj = json.loads(line)
                uid = obj.get(key, "").strip()
                if uid:
                    unique_users.add(uid)
    print(f"📦 Raw reviews ({reviews_dir}): {len(unique_users)} unique users")
    return unique_users


# MAIN
if __name__ == "__main__":    
    print("\n🔍 UNIQUE ITEMS CHECK")
    raw_ids_unique = unique_items_in_raw_csvs(RAW_IDS_DIR)
    raw_metadata_unique = unique_items_in_raw_metadata_dir(RAW_METADATA_DIR, key="parent_asin")
    item_category_unique = unique_items_in_json(ITEM_CATEGORY_MAPPING_FILE)
    item_count_unique = unique_items_in_json(ITEM_COUNT_MAPPING_FILE)
    items_metadata_unique = unique_items_in_jsonl(ITEMS_METADATA_FILE, key="item_id")

    print("\n🔍 UNIQUE USERS CHECK")
    raw_reviews_users = unique_users_in_reviews_dir(RAW_REVIEWS_DIR, key="user_id")
    global_users_profiles = unique_users_in_jsonl(USERS_PROFILES_FILE, key="user_id", check_order=True)
    category_users_global = unique_users_in_directory(USERS_PROFILES_PER_CATEGORY_DIR, key="user_id")
