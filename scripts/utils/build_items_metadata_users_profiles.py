import pathlib, orjson, re, argparse, math
from sortedcontainers import SortedDict
from collections import deque, Counter
from tqdm import tqdm


# Paths
metadata_path = pathlib.Path("data/raw/metadata_5core")
reviews_path = pathlib.Path("data/raw/reviews_5core")
output_path = pathlib.Path("data/processed")
output_path.mkdir(parents=True, exist_ok=True)
output_file = pathlib.Path("data/processed/users_profiles.jsonl")

items_metadata_file = output_path / "items_metadata.jsonl"
users_profiles_dir = output_path / "users_profiles_per_category"
users_profiles_dir.mkdir(parents=True, exist_ok=True)

category_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]


# Constants
NUM_CATEGORIES = len(category_files)
MAX_RECENT = 5
MAX_KEYWORDS = 5
TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+-]{2,}")
GENERIC_STOPWORDS = set([
    "the","and","or","with","for","to","of","in","on","a","an","at","by",
    "from","up","down","out","over","under","again","further","then","once",
    "here","there","when","where","why","how","all","any","both","each","few",
    "more","most","other","some","such","no","nor","not","only","own","same",
    "so","than","too","very","can","will","just","don't","should","now",
    "i","me","my","we","our","you","your","he","him","his","she","her",
    "it","its","they","them","their","is","are","was","were","be","been",
    "being","have","has","had","do","does","did","but","if","because","as",
    "until","while","about","between","into","through","during","before",
    "after","above","below","off","again","once"
])
AMAZON_REVIEW_STOPWORDS = {
    "product","item","buy","bought","purchase","purchased","order","ordered",
    "amazon","shipping","delivery","arrived","packaging","package",
    "price","cost","value","money","worth",
    "use","used","using","works","worked","working",
    "recommend","recommended","recommendation",
    "review","reviews","star","stars","rating","ratings",
    "good","great","nice","bad","poor","excellent","perfect","awesome",
    "quality","cheap","expensive",
    "time","day","days","week","weeks","month","months","year","years",
    "fit","fits","fitting","size","sizes",
    "easy","hard","difficult","simple",
    "got","get","getting","received","receive",
}
STOPWORDS = GENERIC_STOPWORDS.union(AMAZON_REVIEW_STOPWORDS)


# Utility functions
def extract_keywords(texts, max_k=25):
    tokens = []
    for text in texts:
        if not text: 
            continue
        words = [w for w in TOKEN_RE.findall(text.lower()) if w not in STOPWORDS]
        tokens.extend(words)
        tokens.extend(f"{a}_{b}" for a,b in zip(words, words[1:]))
    return [kw for kw,_ in Counter(tokens).most_common(max_k)]

def extract_attributes(details):
    if not isinstance(details, dict):
        return {}
    return {str(k).lower(): v if isinstance(v,(str,int,float,bool)) else "unknown" for k,v in details.items()}

def safe_get(d, key, default_num=float("nan"), default_str="unknown"):
    STRING_FIELDS = {
        "parent_asin", "item_id", "title",
        "store", "main_category", "user_id"
    }
    value = d.get(key, None)
    if isinstance(value, (int,float)):
        return value
    elif isinstance(value, str):
        return value
    else:
        # default based on type
        return default_str if key in STRING_FIELDS else default_num

def build_item_card(meta):
    texts = meta.get("features", []) + meta.get("description", [])
    return {
        "item_id": safe_get(meta, "parent_asin"),
        "title": safe_get(meta, "title"),
        "category": {
            "main": safe_get(meta, "main_category", default_str="unknown"),
            "path": meta.get("categories", [])
        },
        "quality": {
            "average_rating": safe_get(meta, "average_rating", default_num=float("nan")),
            "rating_number": safe_get(meta, "rating_number", default_num=float("nan")),
        },
        "semantic_profile": {
            "store": safe_get(meta, "store", default_str="unknown"),
            "price": safe_get(meta, "price", default_num=float("nan")),
            "keywords": extract_keywords(texts, max_k=25),
            "attributes": extract_attributes(meta.get("details", {}))
        }
    }

def update_user_profile(user, review, item_category):
    rating = review.get("rating", float("nan"))
    # Long-term preferences
    stats = user["long_term_preferences"]["categories"].setdefault(
        item_category, {"avg_rating":float("nan"),"interaction_count":0}
    )
    n = stats["interaction_count"]
    if math.isnan(stats["avg_rating"]):
        stats["avg_rating"] = rating
    else:
        stats["avg_rating"] = (stats["avg_rating"]*n + rating)/(n+1)
    stats["interaction_count"] += 1

    # Recent memory
    user["recent_memory"].append({
        "item_id": review.get("parent_asin","unknown"),
        "rating": rating,
        "timestamp": review.get("timestamp", float("nan"))
    })

    # Semantic interests
    text = f"{review.get('title','')} {review.get('text','')}"
    for kw in extract_keywords([text], max_k=MAX_KEYWORDS):
        if kw not in user["semantic_interests"]:
            user["semantic_interests"].append(kw)
            if len(user["semantic_interests"])>MAX_KEYWORDS:
                user["semantic_interests"].pop(0)

def stringify_keys(d):
    if isinstance(d, dict):
        return {str(k): stringify_keys(v) for k,v in d.items()}
    elif isinstance(d, list):
        return [stringify_keys(v) for v in d]
    else:
        return d

def load_next(f):
    line = f.readline()
    return orjson.loads(line) if line else None

def merge_profiles(profiles):
    merged = {
        "user_id": profiles[0]["user_id"],
        "long_term_preferences": {"categories": {}},
        "recent_memory": [],
        "semantic_interests": []
    }

    # Merge long-term preferences
    for p in profiles:
        for cat, stats in p["long_term_preferences"]["categories"].items():
            merged["long_term_preferences"]["categories"][cat] = stats

    # Merge recent memory (cross-category)
    for p in profiles:
        merged["recent_memory"].extend(p["recent_memory"])

    seen = set()
    deduped = []
    for x in merged["recent_memory"]:
        key = (x["item_id"], x["timestamp"])
        if key not in seen:
            seen.add(key)
            deduped.append(x)
            
    merged["recent_memory"] = sorted(
        deduped,
        key=lambda x: x.get("timestamp", float("nan")),
        reverse=True
    )[:MAX_RECENT]

    # Merge semantic interests
    for p in profiles:
        merged["semantic_interests"].extend(p["semantic_interests"])

    merged["semantic_interests"] = list(dict.fromkeys(
        merged["semantic_interests"]
    ))[-MAX_KEYWORDS * NUM_CATEGORIES:]

    return merged

# Build items metadata
def build_items_metadata():
    print("🏗️ Building items metadata")

    seen_items = set()
    processed = 0
    written = 0

    with open(items_metadata_file,"wb") as out:
        for category in category_files:
            file_path = metadata_path / category
            print(f"🚀 Processing category: {category}")

            with open(file_path,"rb") as f:
                for line in tqdm(f, desc=f"📄 {category}", unit="items"):
                    meta = orjson.loads(line)
                    asin = meta.get("parent_asin")
                    if not asin:
                        continue

                    processed += 1

                    if asin in seen_items:
                        continue   # evita duplicati cross-file

                    seen_items.add(asin)
                    out.write(orjson.dumps(build_item_card(meta)) + b"\n")
                    written += 1

    print(f"📊 Items processed: {processed}")
    print(f"📊 Items written (unique): {written}")
    print(f"📊 Duplicate items skipped: {processed - written}")
    print(f"🎉 Finished building items metadata → {items_metadata_file}\n")


# Build user profiles per category
def build_user_profiles_per_category():
    print("🏗️ Building user profiles per category")
    
    for category in category_files:
        print(f"📄 Processing reviews for category: {category}")

        users = SortedDict()  
        file_path = reviews_path / category

        with open(file_path,"rb") as f:
            for line in tqdm(f, desc=f"📄 {category}", unit="reviews"):
                r = orjson.loads(line)
                uid = r.get("user_id")                
                if not uid:
                    continue

                if uid not in users:
                    users[uid] = {
                        "user_id": uid,
                        "long_term_preferences": {"categories": {}},
                        "recent_memory": deque(maxlen=MAX_RECENT),
                        "semantic_interests": []
                    }
                
                update_user_profile(users[uid], r, category.replace(".jsonl", ""))

        # Write per-category user profiles
        out_file = users_profiles_dir / f"{category.replace('.jsonl','')}_users.jsonl"
        with open(out_file,"wb") as out:
            for uid, u in tqdm(users.items(), desc=f"💾 Writing {category} user profiles"):
                final_user = dict(u)
                # Sort recent memory by timestamp descending and take MAX_RECENT
                final_user["recent_memory"] = sorted(
                    list(u["recent_memory"]), key=lambda x: x.get("timestamp", float("nan")), reverse=True
                )[:MAX_RECENT]
                final_user = stringify_keys(final_user)
                out.write(orjson.dumps(final_user)+b"\n")
        print(f"✅ Saved user profiles for category {category}: {out_file}\n")


# Merge per-category profiles
def merge_user_profiles():
    print("🔗 Starting streaming merge of user profiles")

    total_written = 0
    last_uid = None

    files = [
        open(users_profiles_dir / fname.replace(".jsonl", "_users.jsonl"),"rb")
        for fname in category_files
    ]

    buffers = [load_next(f) for f in files]

    with open(output_file, "wb") as out:
        with tqdm(desc="👥 Merging users", unit="users") as pbar:
            while any(buffers):
                # Find smallest current user_id
                current_uid = min(
                    b["user_id"] for b in buffers if b is not None
                )

                current_profiles = []

                for i, buf in enumerate(buffers):
                    if buf is not None and buf["user_id"] == current_uid:
                        current_profiles.append(buf)
                        buffers[i] = load_next(files[i])

                merged_user = merge_profiles(current_profiles)

                if merged_user["user_id"] == last_uid:
                    raise RuntimeError(f"Duplicate user detected: {last_uid}")

                last_uid = merged_user["user_id"]                                
                out.write(orjson.dumps(merged_user) + b"\n")
                total_written += 1
                pbar.update(1)

    for f in files:
        f.close()

    print(f"📊 Total unique users written: {total_written}")
    print(f"🎉 Merge completed. Output saved to {output_file}")


# Entry point
if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Build items and users profiles")
    parser.add_argument("--mode", choices=["items","users","merge","all"], default="all")
    args = parser.parse_args()

    if args.mode in ["items","all"]:
        build_items_metadata()
    if args.mode in ["users","all"]:
        build_user_profiles_per_category()
    if args.mode in ["merge","all"]:
        merge_user_profiles()

