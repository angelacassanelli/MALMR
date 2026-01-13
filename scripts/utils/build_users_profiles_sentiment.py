import pathlib, orjson, math, argparse
from collections import deque, defaultdict
from textblob import TextBlob
from tqdm import tqdm

"""
User Profiles Builder (memory-efficient)

- Computes per-category cumulative avg sentiment
- Converts avg sentiment to 5 levels
- Maintains recent_memory with valid timestamps
- Optimized for large datasets (no full memory load)
"""

# ---------- PATHS ----------
reviews_path = pathlib.Path("data/raw/reviews_5core")
users_profiles_dir = pathlib.Path("data/processed/users_profiles_per_category_sentiment")
users_profiles_dir.mkdir(parents=True, exist_ok=True)
output_file = pathlib.Path("data/processed/users_profiles_sentiment.jsonl")

category_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

MAX_RECENT = 10
TEST_MODE = True
MAX_TEST_REVIEWS = 100

# ---------- UTILITIES ----------

def safe_get(d, key, default_num=float("nan"), default_str="unknown"):
    STRING_FIELDS = {"parent_asin","item_id","title","store","main_category","user_id"}
    value = d.get(key)
    if isinstance(value, (int, float)):
        return value
    elif isinstance(value, str):
        return value
    else:
        return default_str if key in STRING_FIELDS else default_num

def compute_sentiment(text):
    if not text.strip():
        return 0.0
    polarity = TextBlob(text).sentiment.polarity
    return max(min(polarity, 1.0), -1.0)

def sentiment_to_level(avg):
    if avg <= -0.6: return "Very Negative"
    elif avg <= -0.2: return "Negative"
    elif avg < 0.2: return "Neutral"
    elif avg < 0.6: return "Positive"
    else: return "Very Positive"

def update_stats(stats, rating, polarity):
    """Cumulative update of rating and sentiment."""
    n = stats.get("interaction_count", 0)
    if rating is not None and not math.isnan(rating):
        if math.isnan(stats.get("avg_rating", float("nan"))):
            stats["avg_rating"] = rating
        else:
            stats["avg_rating"] = (stats["avg_rating"] * n + rating) / (n + 1)
    if polarity is not None and not math.isnan(polarity):
        if math.isnan(stats.get("avg_sentiment", float("nan"))):
            stats["avg_sentiment"] = polarity
        else:
            stats["avg_sentiment"] = (stats["avg_sentiment"] * n + polarity) / (n + 1)
        stats["avg_sentiment"] = max(min(stats["avg_sentiment"], 1.0), -1.0)
    stats["interaction_count"] = n + 1

def finalize_stats(stats):
    """Convert cumulative sentiment to level and remove numeric avg."""
    avg = stats.get("avg_sentiment", 0.0)
    stats["sentiment_level"] = sentiment_to_level(avg)
    stats.pop("avg_sentiment", None)

# ---------- BUILD USER PROFILES ----------

def build_user_profiles_per_category():
    print("🏗️ Building user profiles per category…")

    for category_file in category_files:
        category_name = category_file.replace(".jsonl", "")
        users = defaultdict(lambda: {"long_term_preferences": {"categories": {}},
                                     "recent_memory": deque(maxlen=MAX_RECENT)})

        file_path = reviews_path / category_file
        reviews_read = 0

        with open(file_path, "rb") as f:
            for line in tqdm(f, desc=f"📄 Reading {category_file}", unit="reviews"):
                if TEST_MODE and reviews_read >= MAX_TEST_REVIEWS:
                    break
                review = orjson.loads(line)
                reviews_read += 1

                uid = safe_get(review, "user_id")
                if uid == "unknown":
                    continue

                rating = safe_get(review, "rating")
                text = f"{safe_get(review,'title','')} {safe_get(review,'text','')}"
                polarity = compute_sentiment(text)

                stats = users[uid]["long_term_preferences"]["categories"].setdefault(
                    category_name,
                    {"interaction_count": 0, "avg_rating": float("nan"), "avg_sentiment": float("nan")}
                )

                update_stats(stats, rating, polarity)

                # add to recent memory if timestamp valid
                timestamp = safe_get(review, "timestamp", default_num=None)
                if timestamp is not None and not math.isnan(timestamp):
                    users[uid]["recent_memory"].append({
                        "item_id": safe_get(review, "parent_asin"),
                        "rating": rating,
                        "timestamp": timestamp
                    })

        # finalize sentiment levels
        for u in users.values():
            for cat_stats in u["long_term_preferences"]["categories"].values():
                finalize_stats(cat_stats)

        # save per-category profiles
        out_file = users_profiles_dir / f"{category_name}_users.jsonl"
        with open(out_file, "wb") as out:
            for uid, u in users.items():
                u["recent_memory"] = sorted(list(u["recent_memory"]),
                                            key=lambda x: x.get("timestamp", 0),
                                            reverse=True)[:MAX_RECENT]
                out.write(orjson.dumps({**{"user_id": uid}, **u}) + b"\n")
        print(f"✅ Saved {category_name} profiles → {out_file}")

# ---------- MERGE PROFILES ----------

def merge_user_profiles():
    print("\n🔗 Merging user profiles globally…")

    files = [open(users_profiles_dir / f"{fname.replace('.jsonl','')}_users.jsonl", "rb")
             for fname in category_files]
    buffers = [orjson.loads(f.readline()) if f else None for f in files]
    total_written = 0
    last_uid = None

    with open(output_file, "wb") as out:
        while any(buffers):
            current_uid = min(b["user_id"] for b in buffers if b is not None)
            merged_user = {"user_id": current_uid, "long_term_preferences": {"categories": {}}, "recent_memory": []}

            for i, buf in enumerate(buffers):
                if buf and buf["user_id"] == current_uid:
                    # merge categories
                    merged_user["long_term_preferences"]["categories"].update(
                        buf["long_term_preferences"]["categories"]
                    )
                    merged_user["recent_memory"].extend(buf["recent_memory"])
                    line = files[i].readline()
                    buffers[i] = orjson.loads(line) if line else None

            # dedupe recent memory
            seen = set()
            deduped = []
            for x in merged_user["recent_memory"]:
                key = (x["item_id"], x.get("timestamp", 0))
                if key not in seen:
                    seen.add(key)
                    deduped.append(x)
            merged_user["recent_memory"] = sorted(deduped, key=lambda x: x.get("timestamp", 0), reverse=True)[:MAX_RECENT]

            if merged_user["user_id"] == last_uid:
                raise RuntimeError(f"Duplicate user detected: {last_uid}")
            last_uid = merged_user["user_id"]

            out.write(orjson.dumps(merged_user) + b"\n")
            total_written += 1

    for f in files:
        f.close()

    print(f"🎉 Global merge complete — {total_written} users written")
    print(f"📁 Output saved to: {output_file}")

# ---------- ENTRY POINT ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Memory-Efficient Category-Based Sentiment User Profile Builder")
    parser.add_argument("--mode", choices=["users", "merge", "all"], default="all")
    args = parser.parse_args()

    if args.mode in ["users", "all"]:
        build_user_profiles_per_category()
    if args.mode in ["merge", "all"]:
        merge_user_profiles()
