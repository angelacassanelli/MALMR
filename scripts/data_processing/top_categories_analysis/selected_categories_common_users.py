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
    "Tools_and_Home_Improvement",
    # "Patio_Lawn_and_Garden",
]

# --------------------------
# STEP 1: LOAD ALL DATA ONCE
# --------------------------
print(f"\n📂 Loading all CSVs from {DATA_DIR}...\n")

data_per_category = {}
users_per_category = {}

for category in tqdm(categories, desc="Loading data"):
    file_path = os.path.join(DATA_DIR, f"{category}.csv")

    if not os.path.exists(file_path):
        print(f"⚠️ File not found: {file_path}. Skipping.")
        continue

    # Load necessary columns
    df = pd.read_csv(file_path, usecols=["user_id", "parent_asin", "rating"])
    df = df.dropna(subset=["user_id", "parent_asin", "rating"])

    if df.empty:
        print(f"⚠️ Empty or invalid data in {category}. Skipping.")
        continue

    data_per_category[category] = df
    users_per_category[category] = set(df["user_id"])

# --------------------------
# STEP 2: FIND COMMON USERS
# --------------------------
if not users_per_category:
    print("❌ No valid categories found. Terminating.")
    exit()

common_users = set.intersection(*users_per_category.values())
print(f"\n✅ Found {len(common_users):,} users common to all {len(users_per_category)} categories.\n")

if not common_users:
    print("❌ No common users found. Terminating.")
    exit()

# --------------------------
# STEP 3: COMPUTE STATISTICS
# --------------------------
stats_per_category = {}
all_data = []

print("\n📊 Computing statistics for common users only...\n")

for category, df in tqdm(data_per_category.items(), desc="Processing categories"):
    # Filter only common users
    df_common = df[df["user_id"].isin(common_users)]

    if df_common.empty:
        print(f"⚠️ No data for common users in {category}. Skipping.")
        continue

    all_data.append(df_common)

    # --- Compute statistics ---
    unique_users = df_common["user_id"].nunique()
    num_items = df_common["parent_asin"].nunique()
    num_ratings = len(df_common)

    reviews_per_user = df_common.groupby("user_id")["rating"].count()
    avg_reviews_per_user = reviews_per_user.mean() if not reviews_per_user.empty else 0

    reviews_per_item = df_common.groupby("parent_asin")["rating"].count()
    avg_reviews_per_item = reviews_per_item.mean() if not reviews_per_item.empty else 0

    stats_per_category[category] = {
        "unique_users": unique_users,
        "items": num_items,
        "rating_count": num_ratings,
        "avg_reviews_per_user": {"rating": avg_reviews_per_user},
        "avg_reviews_per_item": {"rating": avg_reviews_per_item},
    }

# --------------------------
# STEP 4: CUMULATIVE STATS
# --------------------------
if all_data:
    combined_df = pd.concat(all_data, ignore_index=True)
else:
    combined_df = pd.DataFrame(columns=["user_id", "parent_asin", "rating"])

reviews_per_user = combined_df.groupby("user_id")["rating"].count()
avg_reviews_per_user = reviews_per_user.mean() if not reviews_per_user.empty else 0

reviews_per_item = combined_df.groupby("parent_asin")["rating"].count()
avg_reviews_per_item = reviews_per_item.mean() if not reviews_per_item.empty else 0

# --------------------------
# STEP 5: RESULTS
# --------------------------
print("\n📊 CATEGORY STATISTICS (Common Users Only)\n")

for category, stats in stats_per_category.items():
    print(f"📁 Category: {category}")
    print(f"   👤 Common users in this category: {stats['unique_users']}")
    print(f"   📦 Items: {stats['items']}")
    print(f"   ⭐ Ratings: {stats['rating_count']}")
    print(f"   ➕ Avg reviews per user (rating): {stats['avg_reviews_per_user']['rating']:.2f}")
    print(f"   ➕ Avg reviews per item (rating): {stats['avg_reviews_per_item']['rating']:.2f}")
    print("-" * 60)

# --------------------------
# STEP 6: CUMULATIVE SUMMARY
# --------------------------
print("\n📈 CUMULATIVE STATISTICS (Common Users Only)\n")
print(f"👥 Total common users (across all categories): {len(common_users)}")
print(f"📦 Total unique items: {combined_df['parent_asin'].nunique()}")
print(f"⭐ Total ratings: {len(combined_df)}")
print(f"➕ Avg reviews per user: {avg_reviews_per_user:.2f}")
print(f"➕ Avg reviews per item: {avg_reviews_per_item:.2f}")

print("\n✅ Analysis completed successfully.")
