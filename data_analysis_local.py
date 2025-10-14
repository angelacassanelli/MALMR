import os
import pandas as pd

from tqdm import tqdm
from collections import Counter
from itertools import combinations


DATA_DIR = "./data"

categories = [
    "All_Beauty",
    "Amazon_Fashion",
    "Appliances",
    "Arts_Crafts_and_Sewing",
    "Automotive",
    "Baby_Products",
    "Beauty_and_Personal_Care",
    "Books",
    "CDs_and_Vinyl",
    "Cell_Phones_and_Accessories",
    "Clothing_Shoes_and_Jewelry",
    "Digital_Music",
    "Electronics",
    "Gift_Cards",
    "Grocery_and_Gourmet_Food",
    "Handmade_Products",
    "Health_and_Household",
    "Health_and_Personal_Care",
    "Home_and_Kitchen",
    "Industrial_and_Scientific",
    "Kindle_Store",
    "Magazine_Subscriptions",
    "Movies_and_TV",
    "Musical_Instruments",
    "Office_Products",
    "Patio_Lawn_and_Garden",
    "Pet_Supplies",
    "Software",
    "Sports_and_Outdoors",
    "Subscription_Boxes",
    "Tools_and_Home_Improvement",
    "Toys_and_Games",
    "Video_Games"
]

# ------------
# DATA LOADING
# ------------
print(f"\n📂 Loading data from {DATA_DIR}...\n")

# dictionary mapping category to set of users
users_per_category = {}

# load users for each category
for category in categories:
    file_path = os.path.join(DATA_DIR, f"{category}.csv")
    
    # check if file exists
    if not os.path.exists(file_path):
        print(f"⚠️  File not found: {file_path}. Skipping.")
        continue
        
    print(f"📂 Loading category {category}...")
    
    # read only user_id column to save memory
    df = pd.read_csv(file_path, usecols=["user_id"])
    # store unique users in a set
    users_per_category[category] = set(df["user_id"])

if not users_per_category:
    print("❌ No categories loaded. Terminating.")
    exit()

print(f"✅ Loaded {len(users_per_category)} categories.")

first_category = next(iter(users_per_category))
users_in_first_category = users_per_category[first_category]
print(f"🔍 Sample (first 5) users in category {first_category}: {list(users_in_first_category)[:5]}")


# --------------------------------------------------------------------
#  task 1: find k categories that maximize the number of common users 
# --------------------------------------------------------------------

print(f"\n🎯 Task 1: maximizing common users")

k = 6 # number of categories to select
users_per_category_common = {k: v.copy() for k, v in users_per_category.items()} # copy to avoid modifying original
selected_cats_common = [] # selected categories
common_users = None # set of common users

print("\n")
pbar = tqdm(total=k, desc="maximizing common users")

# greedy selection of categories
while len(selected_cats_common) < k:
    # category that adds the most common users
    best_cat = None
    best_count = -1

    # iterate over remaining categories
    for cat, users in users_per_category_common.items():
        # skip already selected categories
        if cat in selected_cats_common:
            continue
        
        # number of common users if this category is added
        n_common = len(users) if common_users is None else len(common_users & users)

        # update best category if this one is better
        if n_common > best_count:
            best_count = n_common
            best_cat = cat

    # if no category adds common users, stop
    if best_cat is None or best_count == 0:
        break  # no category adds common users

    # update selected categories and common users
    selected_cats_common.append(best_cat)
    common_users = users_per_category_common[best_cat] if common_users is None else common_users & users_per_category_common[best_cat]

    pbar.update(1)
    pbar.set_postfix({
        "category": best_cat, 
        "common_users": best_count
    })

pbar.close()

# print results
print(f"\n🔍 Best {k} categories with common users: {selected_cats_common}")
print(f"🔍 Total common users: {len(common_users) if common_users else 0}")

print(f"\n✅ Completed task 1 – common users summary:")
for cat in selected_cats_common:
    overlap = len(users_per_category[cat] & common_users)
    print(f"    category: {cat} - users in common set: {overlap}")


# --------------------------------------------------------------------
#  task 2: find k categories that maximize the number of unique users
# --------------------------------------------------------------------

print(f"\n🎯 Task 2: maximizing unique users")

k = 6 # number of categories to select
users_per_category_coverage = users_per_category.copy() # copy to avoid modifying original
selected_cats_coverage = [] # selected categories
covered_users = set() # set of covered users

print("\n")
pbar = tqdm(total=k, desc="maximizing unique users")

# greedy selection of categories
while len(selected_cats_coverage) < k and users_per_category_coverage:
    # category that adds the most new users
    best_cat = max(
        users_per_category_coverage.keys(),
        key=lambda c: len(users_per_category_coverage[c] - covered_users)
    )

    # number of new users added by this category
    new_users = users_per_category_coverage.pop(best_cat) - covered_users
    if not new_users:
        break

    # update selected categories and covered users
    selected_cats_coverage.append(best_cat)
    covered_users |= new_users # union update

    pbar.update(1)
    pbar.set_postfix({
        "category": best_cat,
        "new_users": len(new_users),
        "total_coverage": len(covered_users)
    })

pbar.close()

# print results
print(f"\n🔍 Best {k} categories with max number of unique users: {selected_cats_coverage}")
print(f"🔍 Total unique users: {len(covered_users)}")

print(f"\n✅ Completed task 2 – coverage summary:")
for cat in selected_cats_coverage:
    print(f"    category: {cat} - unique users: {len(users_per_category[cat])}")


print("\n📊 SUMMARY STATISTICS\n")

# 1 - Total number of users (counting duplicates)
total_users_count = sum(len(users) for users in users_per_category.values())
print(f"1️⃣ Total number of users (with overlaps, counting duplicates): {total_users_count:,}\n")

# 2 - Total number of unique users across all categories
unique_users_all = set()
for users in users_per_category.values():
    unique_users_all |= users
print(f"2️⃣ Total number of unique users across all categories (no duplicates): {len(unique_users_all):,}\n")


# statistics for selected categories 
selected_cats = [
    "Beauty_and_Personal_Care",
    "Books",    
    "Clothing_Shoes_and_Jewelry",    
    "Electronics",
    "Health_and_Household",    
    "Home_and_Kitchen",
]

unique_users_subset = set()
total_occurrences_subset = 0

for cat in selected_cats:
    users = users_per_category.get(cat, set())
    unique_users_subset |= users           # unique users
    total_occurrences_subset += len(users) # total occurrences

print(f"\n📊 STATISTICS FOR THE 6 SELECTED CATEGORIES:")
print(f"1️⃣ Unique users: {len(unique_users_subset)}")
print(f"2️⃣ Total user occurrences (counting duplicates): {total_occurrences_subset}")

print("\n✅ All tests completed.")