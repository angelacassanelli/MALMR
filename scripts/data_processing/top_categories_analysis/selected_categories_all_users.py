import os
import pandas as pd
from tqdm import tqdm

# --------------------------
# SETTINGS
# --------------------------
DATA_DIR = "scripts/data_processing/data/raw/pureIDs_0core"
categories = [
    "Home_and_Kitchen",
    "Clothing_Shoes_and_Jewelry",
    "Electronics",
    "Health_and_Household",
    "Beauty_and_Personal_Care",
    "Books",
    # "Kindle_Store",
    # "Movies_and_TV",
]

# --------------------------
# MAIN DATA STRUCTURES
# --------------------------
stats_per_category = {}
# cumulative_stats = {
#     "unique_users": set(),
#     "items": set(),
#     "rating_count": 0
# }

# --------------------------
# DATA LOADING AND ANALYSIS
# --------------------------
print(f"\n📂 Loading data from {DATA_DIR}...\n")

all_data = []

for category in tqdm(categories, desc="Processing categories"):
    file_path = os.path.join(DATA_DIR, f"{category}.csv")
    if not os.path.exists(file_path):
        print(f"⚠️ File not found: {file_path}. Skipping.")
        continue

    # --- Load only the required columns ---
    df = pd.read_csv(file_path, usecols=["user_id", "parent_asin", "rating"]) 

    # --- Clean up missing data ---
    df = df.dropna(subset=["user_id", "parent_asin", "rating"])  

    # --– Append to all_data for cumulative stats ---
    all_data.append(df)

    # --- Compute basic counts ---
    unique_users = df["user_id"].nunique()
    num_items = df["parent_asin"].nunique()
    num_ratings = df["rating"].notna().sum()

    # --- Reviews per user ---
    reviews_per_user_rating = df[df["rating"].notna()].groupby("user_id")["rating"].count()

    avg_reviews_per_user_rating = reviews_per_user_rating.mean() if not reviews_per_user_rating.empty else 0

    # --- Reviews per item ---
    reviews_per_item_rating = df[df["rating"].notna()].groupby("parent_asin")["rating"].count()

    avg_reviews_per_item_rating = reviews_per_item_rating.mean() if not reviews_per_item_rating.empty else 0

    # --- Save stats for the category ---
    stats_per_category[category] = {
        "unique_users": unique_users,
        "items": num_items,
        "rating_count": num_ratings,
        "avg_reviews_per_user": {
            "rating": avg_reviews_per_user_rating,
        },
        "avg_reviews_per_item": {
            "rating": avg_reviews_per_item_rating,
        },
    }

    # --- Update cumulative stats ---
    # cumulative_stats["unique_users"].update(df["user_id"].unique())
    # cumulative_stats["items"].update(df["parent_asin"].unique())
    # cumulative_stats["rating_count"] += num_ratings

# --- Reviews per user/item across all categories ---
if all_data:
    combined_df = pd.concat(all_data, ignore_index=True)
else:
    combined_df = pd.DataFrame(columns=["user_id", "parent_asin", "rating"])

reviews_per_user = combined_df.groupby("user_id")["rating"].count()
avg_reviews_per_user = reviews_per_user.mean() if not reviews_per_user.empty else 0

reviews_per_item = combined_df.groupby("parent_asin")["rating"].count()
avg_reviews_per_item = reviews_per_item.mean() if not reviews_per_item.empty else 0

# --------------------------
# RESULTS
# --------------------------
print("\n📊 CATEGORY STATISTICS\n")

for category, stats in stats_per_category.items():
    print(f"📁 Category: {category}")
    print(f"   👤 Unique users: {stats['unique_users']}")
    print(f"   📦 Items: {stats['items']}")
    print(f"   ⭐ Ratings: {stats['rating_count']}")
    print(f"   ➕ Avg reviews per user (rating/title/text): "
          f"{stats['avg_reviews_per_user']['rating']:.2f}")
    print(f"   ➕ Avg reviews per item (rating/title/text): "
          f"{stats['avg_reviews_per_item']['rating']:.2f} ")
    print("-" * 60)

# --------------------------
# CUMULATIVE RESULTS
# --------------------------
print("\n📈 CUMULATIVE STATISTICS ACROSS ALL 6 CATEGORIES\n")
# print(f"👥 Total unique users: {len(cumulative_stats['unique_users'])}")
# print(f"📦 Total unique items: {len(cumulative_stats['items'])}")
# print(f"⭐ Total ratings: {cumulative_stats['rating_count']}")
print(f"📊 Total unique users: {combined_df['user_id'].nunique()}")
print(f"📦 Total unique items: {combined_df['parent_asin'].nunique()}")
print(f"⭐ Total ratings: {len(combined_df)}")
print(f"➕ Avg reviews per user: {avg_reviews_per_user:.2f}")
print(f"➕ Avg reviews per item: {avg_reviews_per_item:.2f}")

print("\n✅ Analysis completed successfully.")
