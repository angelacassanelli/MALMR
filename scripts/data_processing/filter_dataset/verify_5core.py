import pandas as pd
import json
import jsonlines
from collections import defaultdict

"""
Direct counting verification script for Amazon 5-core filtered Reviews and Metadata.

Purpose:
--------
Compute statistics directly from the files (pure IDs CSV, filtered reviews JSONL, filtered metadata JSONL).
All counts are made by directly examining the occurrences in the files. No extra logic or filtering.

Metrics counted per category:
-----------------------------
1. Unique items in pure IDs
2. Unique users in pure IDs
3. Total ratings in pure IDs (number of rows)
4. Unique items in filtered metadata
5. Unique items in filtered reviews
6. Unique users in filtered reviews
7. Total ratings in filtered reviews (count of "rating" fields)
8. Total review records in filtered reviews
9. Duplicate reviews (same user_id & parent_asin multiple times)

Additionally:
-------------
- Cross-category global counts of unique users, unique items, and total ratings
"""

# NOTE:
# -------
# In the filtered 5-core dataset:
# - The number of unique users and unique items should match the Pure IDs dataset,
#   because the filtering ensures that only the users and items present in the Pure IDs are kept.
#
# - However, the total number of ratings (i.e., review records) in the filtered reviews
#   can be **greater than the number of rows in Pure IDs**. This happens because:
#     * In the original reviews dataset, the same user can write multiple reviews for the same item.
#     * Pure IDs contains only **one row per (user, item) pair**, but the filtered reviews include
#       **all actual reviews** by that user for that item.
#
# Therefore:
# - Unique users and unique items counts must match between Pure IDs and filtered reviews.
# - Total ratings in filtered reviews may exceed the total ratings in Pure IDs due to repeated reviews.


categories = [
    "Clothing_Shoes_and_Jewelry",
    "Electronics",
    "Health_and_Household",
    "Home_and_Kitchen",
    "Patio_Lawn_and_Garden",
    "Tools_and_Home_Improvement"
]

pure5_path = "data/raw/pureIDS_5core/{category}.csv"
reviews_out_path = "data/raw/reviews_5core/{category}.jsonl"
meta_out_path = "data/raw/metadata_5core/{category}.jsonl"

# --- Global accumulators ---
global_users = set()
global_items = set()
global_ratings = 0

for cat in categories:
    print(f"\n🔹 Category: {cat}")

    # --- Pure IDs statistics ---
    pure_df = pd.read_csv(pure5_path.format(category=cat))
    pure_users = set(pure_df['user_id'])
    pure_items = set(pure_df['parent_asin'])
    pure_ratings_count = len(pure_df)

    print(f"📊 Pure IDs - Unique users: {len(pure_users)}, Unique items: {len(pure_items)}, Total ratings: {pure_ratings_count}")

    # --- Filtered reviews statistics ---
    users_in_reviews = set()
    items_in_reviews = set()
    total_ratings_value = 0
    pair_counts = defaultdict(int)

    with jsonlines.open(reviews_out_path.format(category=cat)) as reader:
        for obj in reader:
            user = obj['user_id']
            item = obj['parent_asin']
            
            users_in_reviews.add(user)
            items_in_reviews.add(item)
            
            if 'rating' in obj:
                total_ratings_value += 1
            
            pair_counts[(user, item)] += 1

    multiple_reviews = {pair: count for pair, count in pair_counts.items() if count > 1}

    print(f"📝 Filtered Reviews - Unique users: {len(users_in_reviews)}, Unique items: {len(items_in_reviews)}, "
          f"Total ratings: {total_ratings_value}, Total review records: {len(pair_counts)}")
    print(f"⚠️ Pairs with multiple reviews: {len(multiple_reviews)}")

    top_duplicates = sorted(multiple_reviews.items(), key=lambda x: x[1], reverse=True)[:5]
    if top_duplicates:
        print("🏆 Top 5 duplicate (user, item) pairs:")
        for (user, item), count in top_duplicates:
            print(f"   User {user} → Item {item}: {count} ratings")

    # --- Filtered metadata statistics ---
    items_in_meta = set()
    with open(meta_out_path.format(category=cat), "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                items_in_meta.add(obj['parent_asin'])
            except json.JSONDecodeError:
                continue

    print(f"🗂️ Filtered Metadata - Unique items: {len(items_in_meta)}")

    # --- Quick comparison checks ---
    if len(pure_items) != len(items_in_reviews) or len(pure_items) != len(items_in_meta):
        print("❌ Discrepancy in item counts!")
    if len(pure_users) != len(users_in_reviews):
        print("❌ Discrepancy in user counts!")    

    # --- Update global accumulators ---
    global_users.update(users_in_reviews)
    global_items.update(items_in_reviews)
    global_ratings += total_ratings_value

# --- Global totals ---
print("\n🌍 Global cross-category totals:")
print(f"👥 Unique users: {len(global_users)}")
print(f"🛍️ Unique items: {len(global_items)}")
print(f"⭐ Total ratings: {global_ratings}")

print("\n🎉 Verification completed for all categories! 🎉")
