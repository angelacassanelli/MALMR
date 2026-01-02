from collections import deque, Counter
from tqdm import tqdm
import re
import orjson
import pathlib

metadata_path = pathlib.Path("data/raw/metadata_5core")
reviews_path = pathlib.Path("data/raw/reviews_5core")
output_path = pathlib.Path("data/processed")
output_path.mkdir(parents=True, exist_ok=True)

items_metadata_output_file = output_path / "items_metadata.jsonl"
users_profiles_output_file = output_path / "users_profiles.jsonl"

category_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

CHUNK_SIZE = 10000 
MAX_RECENT = 20
MAX_KEYWORDS = 30
STOPWORDS = set([
    "the", "and", "or", "with", "for", "to", "of", "in", "on", "a", "an"
])

# -------------------------
# Utility functions
# -------------------------
def extract_keywords_from_texts(texts, max_k=25):
    tokens = []
    for text in texts:
        if not text:
            continue
        tokens.extend(w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9_+-]{2,}", text.lower())
                      if w not in STOPWORDS)
    return [kw for kw,_ in Counter(tokens).most_common(max_k)]

def extract_attributes(details):
    if not isinstance(details, dict):
        return {}
    attrs = {}
    for k, v in details.items():
        if isinstance(v, (str, int, float, bool)):
            attrs[k.lower()] = v
    return attrs

def build_item_card(meta):
    texts = meta.get("features", []) + meta.get("description", [])
    return {
        "item_id": meta.get("parent_asin"),
        "title": meta.get("title"),
        "category": {
            "main": meta.get("main_category"),
            "path": meta.get("categories", [])
        },
        "quality": {
            "average_rating": meta.get("average_rating", 0.0),
            "rating_number": meta.get("rating_number", 0)
        },
        "semantic_profile": {
            "brand": meta.get("details", {}).get("brand"),
            "price": meta.get("price"),
            "keywords": extract_keywords_from_texts(texts),
            "attributes": extract_attributes(meta.get("details"))
        }
    }

def update_user_profile(user, review, item_category):
    rating = review.get("rating", 0.0)
    ts = review.get("timestamp", 0)

    # Long-term preferences
    cat_stats = user["long_term_preferences"]["categories"].setdefault(
        str(item_category), {"avg_rating": 0.0, "interaction_count": 0}
    )
    count = cat_stats["interaction_count"]
    cat_stats["avg_rating"] = (cat_stats["avg_rating"] * count + rating) / (count + 1)
    cat_stats["interaction_count"] += 1

    # Recent memory
    user["recent_memory"].append({
        "item_id": review.get("parent_asin"),
        "rating": rating,
        "timestamp": ts
    })

    # Semantic interests incremental
    text = f"{review.get('title','')} {review.get('text','')}"
    new_keywords = extract_keywords_from_texts([text], max_k=5)

    existing = set(user["semantic_interests"])
    for kw in new_keywords:
        if len(existing) >= MAX_KEYWORDS:
            break
        if kw not in existing:
            user["semantic_interests"].append(kw)
            existing.add(kw)

# -------------------------
# Build items metadata
# -------------------------
def build_items_metadata():
    print("=== Building items_metadata.jsonl ===")
    with open(items_metadata_output_file, "wb") as out:
        for category in category_files:
            print(f"[ITEMS] Processing category: {category}")
            file_path = metadata_path / category
            count = 0
            with open(file_path, "rb") as f:
                for line in f:
                    meta = orjson.loads(line)
                    if not meta.get("parent_asin"):
                        continue
                    item_card = build_item_card(meta)
                    out.write(orjson.dumps(item_card))
                    out.write(b"\n")
                    count += 1
                    if count % 10000 == 0:
                        print(f"[ITEMS] Processed {count} items in {category}...")
            print(f"[ITEMS] Done category {category}: {count} items processed")
    print("=== Done building items_metadata.jsonl ===\n")

# -------------------------
# Build users profiles
# -------------------------
from collections import deque, Counter
import re
import orjson
import pathlib

metadata_path = pathlib.Path("data/raw/metadata_5core")
reviews_path = pathlib.Path("data/raw/reviews_5core")
output_path = pathlib.Path("data/processed")
output_path.mkdir(parents=True, exist_ok=True)

items_metadata_output_file = output_path / "items_metadata.jsonl"
users_profiles_output_file = output_path / "users_profiles.jsonl"

category_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

MAX_RECENT = 20
MAX_KEYWORDS = 30
STOPWORDS = set([
    "the", "and", "or", "with", "for", "to", "of", "in", "on", "a", "an"
])

# -------------------------
# Utility functions
# -------------------------
def extract_keywords_from_texts(texts, max_k=25):
    tokens = []
    for text in texts:
        if not text:
            continue
        tokens.extend(w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9_+-]{2,}", text.lower())
                      if w not in STOPWORDS)
    return [kw for kw,_ in Counter(tokens).most_common(max_k)]

def extract_attributes(details):
    if not isinstance(details, dict):
        return {}
    attrs = {}
    for k, v in details.items():
        if isinstance(v, (str, int, float, bool)):
            attrs[k.lower()] = v
    return attrs

def build_item_card(meta):
    texts = meta.get("features", []) + meta.get("description", [])
    return {
        "item_id": meta.get("parent_asin"),
        "title": meta.get("title"),
        "category": {
            "main": meta.get("main_category"),
            "path": meta.get("categories", [])
        },
        "quality": {
            "average_rating": meta.get("average_rating", 0.0),
            "rating_number": meta.get("rating_number", 0)
        },
        "semantic_profile": {
            "brand": meta.get("details", {}).get("brand"),
            "price": meta.get("price"),
            "keywords": extract_keywords_from_texts(texts),
            "attributes": extract_attributes(meta.get("details"))
        }
    }

def update_user_profile(user, review, item_category):
    rating = review.get("rating", 0.0)
    ts = review.get("timestamp", 0)

    # Long-term preferences
    cat_stats = user["long_term_preferences"]["categories"].setdefault(
        str(item_category), {"avg_rating": 0.0, "interaction_count": 0}
    )
    count = cat_stats["interaction_count"]
    cat_stats["avg_rating"] = (cat_stats["avg_rating"] * count + rating) / (count + 1)
    cat_stats["interaction_count"] += 1

    # Recent memory
    user["recent_memory"].append({
        "item_id": review.get("parent_asin"),
        "rating": rating,
        "timestamp": ts
    })

    # Semantic interests incremental
    text = f"{review.get('title','')} {review.get('text','')}"
    new_keywords = extract_keywords_from_texts([text], max_k=5)

    existing = set(user["semantic_interests"])
    for kw in new_keywords:
        if len(existing) >= MAX_KEYWORDS:
            break
        if kw not in existing:
            user["semantic_interests"].append(kw)
            existing.add(kw)

# -------------------------
# Build items metadata
# -------------------------
def build_items_metadata():
    print("=== Building items_metadata.jsonl ===")
    with open(items_metadata_output_file, "wb") as out:
        for category in category_files:
            print(f"[ITEMS] Processing category: {category}")
            file_path = metadata_path / category
            count = 0
            with open(file_path, "rb") as f:
                for line in f:
                    meta = orjson.loads(line)
                    if not meta.get("parent_asin"):
                        continue
                    item_card = build_item_card(meta)
                    out.write(orjson.dumps(item_card))
                    out.write(b"\n")
                    count += 1
                    if count % 10000 == 0:
                        print(f"[ITEMS] Processed {count} items in {category}...")
            print(f"[ITEMS] Done category {category}: {count} items processed")
    print("=== Done building items_metadata.jsonl ===\n")

# -------------------------
# Build users profiles
# -------------------------
from tqdm import tqdm

CHUNK_SIZE = 10000  # Numero di utenti da scrivere a blocchi

def build_users_profiles():
    print("=== Building users_profiles.jsonl ===")
    print("[USERS] Loading asin -> category map from items metadata...")
    asin_to_category = {}
    with open(items_metadata_output_file, "rb") as f:
        for line in tqdm(f, desc="Loading items metadata", unit="items"):
            item = orjson.loads(line)
            asin_to_category[item["item_id"]] = item["category"]["main"]
    print(f"[USERS] Loaded {len(asin_to_category)} items.\n")

    users = {}
    with open(users_profiles_output_file, "wb") as out:
        for category in category_files:
            print(f"[USERS] Processing reviews for category: {category}")
            file_path = reviews_path / category
            count = 0

            with open(file_path, "rb") as f:
                for line in tqdm(f, desc=f"Reviews {category}", unit="reviews"):
                    r = orjson.loads(line)
                    user_id = r.get("user_id")
                    parent_asin = r.get("parent_asin")
                    if not user_id or parent_asin not in asin_to_category:
                        continue
                    if user_id not in users:
                        users[user_id] = {
                            "user_id": user_id,
                            "long_term_preferences": {"categories": {}},
                            "recent_memory": deque(maxlen=MAX_RECENT),
                            "semantic_interests": []
                        }
                    update_user_profile(users[user_id], r, asin_to_category[parent_asin])
                    count += 1

                    # Scrittura a chunk
                    if len(users) >= CHUNK_SIZE:
                        for u in users.values():
                            u["recent_memory"] = list(u["recent_memory"])
                            out.write(orjson.dumps(u))
                            out.write(b"\n")
                        users.clear()  # svuota il dizionario per liberare memoria

            print(f"[USERS] Done category {category}: {count} reviews processed")

        # Scrivi eventuali utenti rimasti
        if users:
            for u in users.values():
                u["recent_memory"] = list(u["recent_memory"])
                out.write(orjson.dumps(u))
                out.write(b"\n")
            users.clear()

    print("=== Done building users_profiles.jsonl ===\n")

# -------------------------
# Script entry point
# -------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build items or users datasets")
    parser.add_argument(
        "--mode",
        choices=["items", "users", "all"],
        default="all",
        help="Choose which dataset to build"
    )
    args = parser.parse_args()

    if args.mode in ["items", "all"]:
        build_items_metadata()
    if args.mode in ["users", "all"]:
        build_users_profiles()
