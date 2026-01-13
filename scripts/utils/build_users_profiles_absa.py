import pathlib, orjson, math, argparse
from collections import deque
from sortedcontainers import SortedDict
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import spacy
from textblob import TextBlob

"""
User Profiles Builder with Aspect-Based Sentiment Analysis (ABSA)

This script processes Amazon review datasets to build per-user profiles enriched
with semantic preferences derived from Aspect-Based Sentiment Analysis.

The pipeline runs in two stages:

Stage 1 - Per-category profile construction
-------------------------------------------
- Reads review JSONL files per category
- For each review:
    * extracts aspect terms using noun chunks
    * assigns sentiment polarity to each aspect via spaCyTextBlob
    * classifies aspects into liked or disliked preferences
- Updates user profiles with:
    * long-term preferences (average rating + interaction count)
    * recent memory (latest item interactions with timestamps)
    * semantic preferences (liked and disliked aspects per category)
- Limits number of extracted preferences per category per user
- Saves per-category user files sorted by user_id

Stage 2 - Global profile merging
--------------------------------
- Streams sorted per-category user files
- Merges profiles of the same user across categories
- Deduplicates recent memory globally
- Does NOT trim preferences again globally
- Ensures each user appears exactly once in the global output

Test mode
---------
When enabled, only the first N reviews per category file are processed.
This speeds up debugging without altering the logic.

Output
------
- category-wise user profile JSONL files
- globally merged user profile JSONL file

"""

# ---------- PATHS ----------
reviews_path = pathlib.Path("data/raw/reviews_5core")
users_profiles_dir = pathlib.Path("data/processed/users_profiles_per_category_absa")
users_profiles_dir.mkdir(parents=True, exist_ok=True)
output_file = pathlib.Path("data/processed/users_profiles_absa.jsonl")

category_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

# ---------- CONSTANTS ----------
MAX_RECENT = 10
MAX_PREFERENCES_PER_CATEGORY = 200
BATCH_SIZE = 400
NUM_THREADS = 8

# ---------- TEST MODE ----------
TEST_MODE = True
MAX_TEST_REVIEWS = 100

# ---------- NLP SETUP ----------
print("🧠 Loading spaCy model with TextBlob…")
nlp = spacy.load("en_core_web_md")

# ---------- UTILITIES ----------

def safe_get(d, key, default_num=float("nan"), default_str="unknown"):
    """Robust safe getter that avoids crashes from missing keys."""
    STRING_FIELDS = {
        "parent_asin","item_id","title",
        "store","main_category","user_id"
    }
    value = d.get(key, None)
    if isinstance(value, (int, float)):
        return value
    elif isinstance(value, str):
        return value
    else:
        return default_str if key in STRING_FIELDS else default_num


def extract_absa_preferences(text):
    """
    Aspect-Based Sentiment Analysis (ABSA) using spaCy noun chunks + TextBlob.

    For each noun chunk, compute polarity using TextBlob on the chunk text itself.

    Returns:
        liked: list of aspects with positive sentiment
        disliked: list of aspects with negative sentiment
    """
    liked, disliked = [], []

    if not text.strip():
        return liked, disliked

    doc = nlp(text)  # Process full review once

    for chunk in doc.noun_chunks:
        aspect = chunk.text.lower().strip()
        # Compute polarity using TextBlob on the chunk text
        polarity = TextBlob(aspect).sentiment.polarity

        if polarity > 0.15:
            liked.append(aspect)
        elif polarity < -0.15:
            disliked.append(aspect)

    return liked, disliked


def update_user_profile(user, review, item_category):
    """Update user's long-term stats and recent memory."""
    rating = safe_get(review, "rating")

    if rating is not None and not math.isnan(rating):
        stats = user["long_term_preferences"]["categories"].setdefault(
            item_category,
            {"avg_rating": float("nan"), "interaction_count": 0}
        )
        n = stats["interaction_count"]
        if math.isnan(stats["avg_rating"]):
            stats["avg_rating"] = rating
        else:
            stats["avg_rating"] = (stats["avg_rating"] * n + rating) / (n + 1)
        stats["interaction_count"] += 1

    timestamp = safe_get(review, "timestamp", default_num=None)
    if timestamp is not None and not math.isnan(timestamp):
        user["recent_memory"].append({
            "item_id": safe_get(review, "parent_asin"),
            "rating": rating,
            "timestamp": timestamp
        })


def add_preferences_to_user(user, liked, disliked, item_category):
    """
    Add ABSA preferences to user profile.
    Enforces MAX_PREFERENCES_PER_CATEGORY limit.
    """
    sem = user.setdefault("semantic_preferences", {})
    cat = sem.setdefault(item_category, {"liked": [], "disliked": []})

    for aspect in liked:
        if aspect not in cat["liked"]:
            cat["liked"].append(aspect)
            if len(cat["liked"]) > MAX_PREFERENCES_PER_CATEGORY:
                cat["liked"].pop(0)

    for aspect in disliked:
        if aspect not in cat["disliked"]:
            cat["disliked"].append(aspect)
            if len(cat["disliked"]) > MAX_PREFERENCES_PER_CATEGORY:
                cat["disliked"].pop(0)


def process_review_batch(batch):
    """Batch ABSA processing executed within thread pool."""
    results = []
    for review in batch:
        text = f"{safe_get(review,'title','')} {safe_get(review,'text','')}"
        liked, disliked = extract_absa_preferences(text)
        results.append((review, liked, disliked))
    return results


def stringify_keys(d):
    """Convert keys to strings to ensure JSON compatibility."""
    if isinstance(d, dict):
        return {str(k): stringify_keys(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [stringify_keys(v) for v in d]
    else:
        return d


# ---------- BUILD PER-CATEGORY PROFILES ----------

def build_user_profiles_per_category():
    print("🏗️ Building user profiles per category using ABSA…")

    for category in category_files:
        print(f"\n📂 Processing category file: {category}")

        users = SortedDict()
        file_path = reviews_path / category

        batch, futures = [], []

        with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            with open(file_path, "rb") as f:
                reviews_read = 0
                for line in tqdm(f, desc=f"📄 Reading {category}", unit="reviews"):
                    if TEST_MODE and reviews_read >= MAX_TEST_REVIEWS:
                        break

                    review = orjson.loads(line)
                    reviews_read += 1

                    uid = safe_get(review, "user_id")
                    if uid == "unknown":
                        continue

                    if uid not in users:
                        users[uid] = {
                            "user_id": uid,
                            "long_term_preferences": {"categories": {}},
                            "recent_memory": deque(maxlen=MAX_RECENT),
                            "semantic_preferences": {}
                        }

                    batch.append(review)

                    if len(batch) >= BATCH_SIZE:
                        futures.append(executor.submit(process_review_batch, batch))
                        batch = []

                if batch:
                    futures.append(executor.submit(process_review_batch, batch))

            for future in tqdm(as_completed(futures), total=len(futures), desc="🧠 Running ABSA"):
                for review, liked, disliked in future.result():
                    uid = safe_get(review, "user_id")
                    update_user_profile(users[uid], review, category.replace(".jsonl", ""))
                    add_preferences_to_user(users[uid], liked, disliked, category.replace(".jsonl", ""))

        out_file = users_profiles_dir / f"{category.replace('.jsonl','')}_users.jsonl"

        with open(out_file, "wb") as out:
            for uid, u in tqdm(users.items(), desc=f"💾 Saving {category} profiles"):
                final_user = dict(u)
                final_user["recent_memory"] = sorted(
                    list(u["recent_memory"]),
                    key=lambda x: x.get("timestamp", 0),
                    reverse=True
                )[:MAX_RECENT]
                final_user = stringify_keys(final_user)
                out.write(orjson.dumps(final_user) + b"\n")

        print(f"✅ Saved user profiles for {category} → {out_file}")


# ---------- MERGE GLOBAL PROFILES ----------

def load_next(f):
    line = f.readline()
    return orjson.loads(line) if line else None


def merge_profiles(profiles):
    merged = {
        "user_id": profiles[0]["user_id"],
        "long_term_preferences": {"categories": {}},
        "recent_memory": [],
        "semantic_preferences": {}
    }

    for p in profiles:
        for cat, stats in p["long_term_preferences"]["categories"].items():
            merged["long_term_preferences"]["categories"][cat] = stats

        merged["recent_memory"].extend(p["recent_memory"])

        for cat, pref in p.get("semantic_preferences", {}).items():
            tgt = merged["semantic_preferences"].setdefault(cat, {"liked": [], "disliked": []})

            for a in pref["liked"]:
                if a not in tgt["liked"]:
                    tgt["liked"].append(a)

            for a in pref["disliked"]:
                if a not in tgt["disliked"]:
                    tgt["disliked"].append(a)

    # dedupe recent memory globally
    seen = set()
    deduped = []
    for x in merged["recent_memory"]:
        key = (x["item_id"], x.get("timestamp", 0))
        if key not in seen:
            seen.add(key)
            deduped.append(x)

    merged["recent_memory"] = sorted(
        deduped,
        key=lambda x: x.get("timestamp", 0),
        reverse=True
    )[:MAX_RECENT]

    return merged


def merge_user_profiles():
    print("\n🔗 Starting global profile merge…")

    files = [
        open(users_profiles_dir / f"{fname.replace('.jsonl','')}_users.jsonl", "rb")
        for fname in category_files
    ]

    buffers = [load_next(f) for f in files]

    total_written = 0
    last_uid = None

    with open(output_file, "wb") as out:
        with tqdm(desc="👥 Merging users", unit="users") as pbar:
            while any(buffers):
                current_uid = min(b["user_id"] for b in buffers if b is not None)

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

    print(f"🎉 Global merge complete — {total_written} users written")
    print(f"📁 Output saved to: {output_file}")


# ---------- ENTRY POINT ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ABSA User Profile Builder")
    parser.add_argument("--mode", choices=["users", "merge", "all"], default="all")
    args = parser.parse_args()

    if args.mode in ["users", "all"]:
        build_user_profiles_per_category()

    if args.mode in ["merge", "all"]:
        merge_user_profiles()
