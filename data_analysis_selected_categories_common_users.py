import os
import pandas as pd
from tqdm import tqdm

# --------------------------
# SETTINGS
# --------------------------
DATA_DIR = "./data/pureIDs_0core"
categories = [
    "Home_and_Kitchen",
    "Clothing_Shoes_and_Jewelry",
    "Electronics",
    "Health_and_Household",
    "Beauty_and_Personal_Care",
    "Tools_and_Home_Improvement",
    # "Patio_Lawn_and_Garden"
]

# --------------------------
# STEP 1: FIND COMMON USERS
# --------------------------
print(f"\n🔍 Finding users common to all {len(categories)} categories...\n")

users_per_category = {}
for category in tqdm(categories, desc="Loading user sets"):
    file_path = os.path.join(DATA_DIR, f"{category}.csv")
    if not os.path.exists(file_path):
        print(f"⚠️ File not found: {file_path}. Skipping.")
        continue
    
    # Load only user_id column to find intersections
    df_users = pd.read_csv(file_path, usecols=["user_id"]).dropna(subset=["user_id"])
    users_per_category[category] = set(df_users["user_id"])

# Find intersection across all loaded categories
common_users = set.intersection(*users_per_category.values()) if users_per_category else set()

print(f"\n✅ Found {len(common_users):,} users common to all {len(users_per_category)} categories.\n")

if not common_users:
    print("❌ No common users found. Terminating.")
    exit()

# --------------------------
# STEP 2: COMPUTE STATISTICS ONLY FOR COMMON USERS
# --------------------------
stats_per_category = {}
cumulative_stats = {
    "unique_users": set(),
    "items": set(),
    "rating_count": 0,
}

print("\n📊 Computing statistics for common users only...\n")

for category in tqdm(categories, desc="Processing categories"):
    file_path = os.path.join(DATA_DIR, f"{category}.csv")
    if not os.path.exists(file_path):
        print(f"⚠️ File not found: {file_path}. Skipping.")
        continue

    # Load only relevant columns
    df = pd.read_csv(file_path, usecols=["user_id", "parent_asin", "rating"])
    df = df.dropna(subset=["user_id", "parent_asin", "rating"])

    # Filter rows to keep only users in the common set
    df = df[df["user_id"].isin(common_users)]

    if df.empty:
        print(f"⚠️ No data for common users in {category}. Skipping.")
        continue

    # --- Compute statistics ---
    unique_users = df["user_id"].nunique()
    num_items = df["parent_asin"].nunique()
    num_ratings = df["rating"].notna().sum()

    # --- Reviews per user ---
    reviews_per_user = df.groupby("user_id")["rating"].count()
    avg_reviews_per_user = reviews_per_user.mean() if not reviews_per_user.empty else 0

    # --- Reviews per item ---
    reviews_per_item = df.groupby("parent_asin")["rating"].count()
    avg_reviews_per_item = reviews_per_item.mean() if not reviews_per_item.empty else 0

    # --- Save per-category stats ---
    stats_per_category[category] = {
        "unique_users": unique_users,
        "items": num_items,
        "rating_count": num_ratings,
        "avg_reviews_per_user": avg_reviews_per_user,
        "avg_reviews_per_item": avg_reviews_per_item,
    }

    # --- Update cumulative stats ---
    cumulative_stats["unique_users"].update(df["user_id"].unique())
    cumulative_stats["items"].update(df["parent_asin"].unique())
    cumulative_stats["rating_count"] += num_ratings

# --------------------------
# STEP 3: DISPLAY RESULTS
# --------------------------
print("\n📊 CATEGORY STATISTICS (Common Users Only)\n")

for category, stats in stats_per_category.items():
    print(f"📁 Category: {category}")
    print(f"   👤 Common users in this category: {stats['unique_users']}")
    print(f"   📦 Items: {stats['items']}")
    print(f"   ⭐ Ratings: {stats['rating_count']}")
    print(f"   ➕ Avg reviews per user: {stats['avg_reviews_per_user']:.2f}")
    print(f"   ➕ Avg reviews per item: {stats['avg_reviews_per_item']:.2f}")
    print("-" * 60)

# --------------------------
# STEP 4: CUMULATIVE SUMMARY
# --------------------------
print("\n📈 CUMULATIVE STATISTICS (Common Users Only)\n")
print(f"👥 Total common users (across all categories): {len(common_users)}")
print(f"📦 Total unique items: {len(cumulative_stats['items'])}")
print(f"⭐ Total ratings: {cumulative_stats['rating_count']}")
print("\n✅ Analysis completed successfully.")
