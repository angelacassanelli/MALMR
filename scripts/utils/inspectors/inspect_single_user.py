import csv
import json
import argparse
from pathlib import Path
from tqdm import tqdm
import random

"""
Purpose:
--------
This script extracts and inspects user profiles from your processed dataset.

Functionality:
--------------
1. Determines a user_id to inspect:
   - If provided via the optional '--user_id' argument, that ID is used.
   - If no ID is provided, a random user_id is sampled from the raw CSV files 
     in 'data/raw/pureIDS_5core'.

2. Retrieves the global user profile for the selected user from 
   'data/processed/user_profiles.jsonl'.

3. Retrieves per-category user profiles for the selected user from all JSONL 
   files in 'data/processed/user_profiles_per_category'.

4. Displays the retrieved profiles in a readable JSON format.

Features:
---------
- Works with both CSV and JSONL formats from your processed dataset.
- Allows sampling a random user_id for exploratory checks or specifying one explicitly.

Usage:
------
- To extract a specific user profile:
    python3 sample_user_profile.py --user_id USER_ID

- To extract a random user profile:
    python3 sample_user_profile.py
"""


# PATH CONFIGURATION

RAW_IDS_DIR = Path("data/raw/pureIDS_5core")
USER_PROFILES_FILE = Path("data/processed/user_profiles.jsonl")
USER_PROFILES_PER_CATEGORY_DIR = Path("data/processed/user_profiles_per_category")
RAW_REVIEWS_DIR = Path("data/raw/reviews_5core")
RAW_REVIEW_FILES = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]


# UTILITY FUNCTIONS

def sample_user_from_csv(csv_dir):
    """Extract a sample user_id from the first CSV found, with progress bar."""
    csv_files = list(csv_dir.glob("*.csv"))
    for csv_file in tqdm(csv_files, desc="Scanning CSV files"):
        with open(csv_file, newline="", encoding="utf-8-sig") as f:
            reader = list(csv.DictReader(f))
            if reader and "user_id" in reader[0].keys():
                user_ids = [row.get("user_id", "").strip() for row in reader if row.get("user_id", "").strip()]
                if user_ids:
                    uid = random.choice(user_ids)
                    print(f"🎯 Random sample user_id extracted from {csv_file.name}: {uid}")
                    return uid
    return None


def extract_user_profiles_from_jsonl(jsonl_file, user_id, key="user_id"):
    """Extract the user profile for a specific user_id from a JSONL file, with progress bar."""
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {jsonl_file.name}"):
            obj = json.loads(line)
            if obj.get(key) == user_id:
                return obj
    return None


def extract_user_profiles_per_category(user_id, directory):
    """Extract user profiles for a user_id from all per-category JSONL files, with progress bar."""
    profiles = {}
    files = list(directory.glob("*.jsonl"))
    for file in tqdm(files, desc="Processing per-category profiles"):
        profile = extract_user_profiles_from_jsonl(file, user_id)
        if profile:
            category = file.stem.replace("_users", "")
            profiles[category] = profile
    return profiles


def extract_raw_reviews_per_category(user_id, reviews_dir, category_files, max_reviews=None):
    """Extract raw reviews for a user_id from each category JSONL."""
    results = {}
    for filename in category_files:
        path = reviews_dir / filename
        if not path.exists():
            continue
        category = filename.replace(".jsonl", "")
        user_reviews = []
        with open(path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Reading raw reviews for {category}"):
                obj = json.loads(line)
                if obj.get("user_id") == user_id:
                    user_reviews.append(obj)
                    if max_reviews is not None and len(user_reviews) >= max_reviews:
                        break
        if user_reviews:
            results[category] = user_reviews
    return results



# MAIN

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample user profile extraction")
    parser.add_argument("--user_id", type=str, default=None, help="Specify a user_id to extract")
    parser.add_argument("--max-reviews", type=int, default=None,
                        help="Max raw reviews per category to print (default: all).")
    args = parser.parse_args()

    # 1️⃣ Determine user_id: either passed as argument or randomly sampled
    sample_user = args.user_id or sample_user_from_csv(RAW_IDS_DIR)
    if not sample_user:
        print("⚠️ No user_id found in raw CSVs")
        exit(1)
    print(f"\n🔹 Using user_id: {sample_user}")

    # 2️⃣ Extract global user profile
    global_profile = extract_user_profiles_from_jsonl(USER_PROFILES_FILE, sample_user)
    if global_profile:
        print(f"\n🌍 Global profile for user {sample_user}:")
        print(json.dumps(global_profile, indent=2))
    else:
        print(f"⚠️ No global profile found for user {sample_user}")

    # 3️⃣ Extract per-category user profiles
    category_profiles = extract_user_profiles_per_category(sample_user, USER_PROFILES_PER_CATEGORY_DIR)
    if category_profiles:
        print(f"\n📂 Per-category profiles for user {sample_user}:")
        for cat, profile in category_profiles.items():
            print(f"\nCategory: {cat}")
            print(json.dumps(profile, indent=2))
    else:
        print(f"⚠️ No per-category profiles found for user {sample_user}")

    # 4️⃣ Extract raw reviews per category
    raw_reviews = extract_raw_reviews_per_category(
        sample_user,
        RAW_REVIEWS_DIR,
        RAW_REVIEW_FILES,
        max_reviews=args.max_reviews,
    )
    if raw_reviews:
        print(f"\n⭐️ Raw reviews for user {sample_user} (per category):")
        for cat, reviews in raw_reviews.items():
            print(f"\nCategory: {cat} | Reviews: {len(reviews)}")
            for r in reviews:
                print(json.dumps(r, indent=2))
    else:
        print(f"⚠️ No raw reviews found for user {sample_user}")
