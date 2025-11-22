import os
import pandas as pd
from tqdm import tqdm
from itertools import combinations

DATA_DIR = "scripts/data_processing/data/raw/pureIDs_5core"

categories = [
    "All_Beauty","Amazon_Fashion","Appliances","Arts_Crafts_and_Sewing","Automotive",
    "Baby_Products","Beauty_and_Personal_Care","Books","CDs_and_Vinyl","Cell_Phones_and_Accessories",
    "Clothing_Shoes_and_Jewelry","Digital_Music","Electronics","Gift_Cards","Grocery_and_Gourmet_Food",
    "Handmade_Products","Health_and_Household","Health_and_Personal_Care","Home_and_Kitchen",
    "Industrial_and_Scientific","Kindle_Store","Magazine_Subscriptions","Movies_and_TV",
    "Musical_Instruments","Office_Products","Patio_Lawn_and_Garden","Pet_Supplies","Software",
    "Sports_and_Outdoors","Subscription_Boxes","Tools_and_Home_Improvement","Toys_and_Games","Video_Games"
]

# -------------------
# DATA LOADING
# -------------------
users_per_category = {}
for category in categories:
    file_path = os.path.join(DATA_DIR, f"{category}.csv")
    if not os.path.exists(file_path):
        continue
    df = pd.read_csv(file_path, usecols=["user_id"])
    users_per_category[category] = set(df["user_id"])

if not users_per_category:
    raise RuntimeError("No data loaded!")

print(f"✅ Loaded {len(users_per_category)} categories.")

# -------------------
# HELPER FUNCTION
# -------------------
def greedy_max_common(users_dict, k):
    selected = []
    common_users = None
    remaining = set(users_dict.keys())

    print("\n🔹 Selecting categories (common users)...")
    for _ in tqdm(range(k), desc="Selecting"):
        best_cat = None
        best_count = -1
        for cat in remaining:
            users = users_dict[cat]
            n_common = len(users) if common_users is None else len(common_users & users)
            if n_common > best_count:
                best_count = n_common
                best_cat = cat
        if best_cat is None or best_count == 0:
            break
        selected.append(best_cat)
        common_users = users_dict[best_cat] if common_users is None else common_users & users_dict[best_cat]
        remaining.remove(best_cat)

    print("🔹 Improving selection (swap phase)...")
    improved = True
    while improved:
        improved = False
        for i, cat_selected in enumerate(tqdm(selected, desc="Swap phase", leave=False)):
            for cat_candidate in remaining:
                temp_selected = selected[:i] + [cat_candidate] + selected[i+1:]
                temp_common = set.intersection(*(users_dict[c] for c in temp_selected))
                if len(temp_common) > len(common_users):
                    selected[i] = cat_candidate
                    common_users = temp_common
                    remaining.add(cat_selected)
                    remaining.remove(cat_candidate)
                    improved = True
                    break
            if improved:
                break

    return selected, common_users


def greedy_max_unique(users_dict, k):
    selected = []
    covered_users = set()
    remaining = set(users_dict.keys())

    print("\n🔹 Selecting categories (unique users)...")
    for _ in tqdm(range(k), desc="Selecting"):
        best_cat = max(remaining, key=lambda c: len(users_dict[c] - covered_users))
        new_users = users_dict[best_cat] - covered_users
        if not new_users:
            break
        selected.append(best_cat)
        covered_users |= new_users
        remaining.remove(best_cat)

    print("🔹 Improving selection (swap phase)...")
    improved = True
    while improved:
        improved = False
        for i, cat_selected in enumerate(tqdm(selected, desc="Swap phase", leave=False)):
            for cat_candidate in remaining:
                temp_selected = selected[:i] + [cat_candidate] + selected[i+1:]
                temp_union = set.union(*(users_dict[c] for c in temp_selected))
                if len(temp_union) > len(covered_users):
                    selected[i] = cat_candidate
                    covered_users = temp_union
                    remaining.add(cat_selected)
                    remaining.remove(cat_candidate)
                    improved = True
                    break
            if improved:
                break

    return selected, covered_users

# -------------------
# TASK 1 – COMMON USERS
# -------------------
k = 6
best_common_cats, common_users = greedy_max_common(users_per_category, k)
print(f"\n🎯 Best {k} categories with max common users: {best_common_cats}")
print(f"Total common users: {len(common_users)}")

# -------------------
# TASK 2 – UNIQUE USERS
# -------------------
best_unique_cats, unique_users = greedy_max_unique(users_per_category, k)
print(f"\n🎯 Best {k} categories with max unique users: {best_unique_cats}")
print(f"Total unique users: {len(unique_users)}")

print(f"\n✅ Completed both tasks.")