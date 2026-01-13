import pathlib, orjson, math, argparse, json
from collections import deque, defaultdict
from sortedcontainers import SortedDict
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from ollama import chat
import time

"""
User Profiles Builder with Optimized LLM Preference Extraction (Qwen3 via Ollama)

Improvements:
1. 1 call per user (all reviews aggregated)
2. Prompt structured + few-shot example
3. Robust JSON parsing with fallback
4. Detailed logging
5. Expanded semantic traits
"""

# ---------- PATHS ----------
reviews_path = pathlib.Path("data/raw/reviews_5core")
users_profiles_dir = pathlib.Path("data/processed/users_profiles_per_category_llm")
users_profiles_dir.mkdir(parents=True, exist_ok=True)
output_file = pathlib.Path("data/processed/users_profiles_llm.jsonl")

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
NUM_THREADS = 1

TEST_MODE = True
MAX_TEST_REVIEWS = 10

# ---------- UTILITIES ----------
def safe_get(d, key, default=None):
    return d.get(key, default)

def stringify_keys(d):
    if isinstance(d, dict):
        return {str(k): stringify_keys(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [stringify_keys(v) for v in d]
    return d

# ---------- LLM CALL ----------
def extract_preferences_from_reviews(full_text, retries=3, wait=5):
    """
    Uses Ollama chat API to extract liked, disliked, general_traits from multiple reviews
    """
    prompt = f'''
You are an AI assistant. Analyze the following user reviews and extract general tastes, dislikes, and personality traits. Ignore product-specific details.

Example:
Input: "I love high-quality kitchen gadgets but hate flimsy plastic tools."
Output:
{{
  "liked": ["high-quality kitchen gadgets"],
  "disliked": ["flimsy plastic tools"],
  "general_traits": ["prefers quality"]
}}

Now analyze the following reviews:
{full_text}

Return JSON ONLY in the same format.
'''

    for attempt in range(retries):
        try:
            response = chat(
                model='qwen3:1.7b',
                messages=[{'role': 'user', 'content': prompt}]
            )
            content = response.message.content
            try:
                data = json.loads(content)
                return data.get("liked", []), data.get("disliked", []), data.get("general_traits", [])
            except json.JSONDecodeError:
                print("⚠️ Malformed JSON from LLM, retrying…")
        except Exception as e:
            print(f"⚠️ LLM call failed (attempt {attempt+1}/{retries}): {e}")
        time.sleep(wait)
    # fallback empty
    return [], [], []

# ---------- PROFILE UPDATE HELPERS ----------
def update_user_profile(user, review, item_category):
    rating = safe_get(review, "rating")
    timestamp = safe_get(review, "timestamp")

    if rating is not None:
        stats = user["long_term_preferences"]["categories"].setdefault(
            item_category, {"avg_rating": None, "interaction_count": 0}
        )
        n = stats["interaction_count"]
        if stats["avg_rating"] is None:
            stats["avg_rating"] = rating
        else:
            stats["avg_rating"] = (stats["avg_rating"] * n + rating) / (n + 1)
        stats["interaction_count"] += 1

    if timestamp is not None:
        user["recent_memory"].append({
            "item_id": safe_get(review, "parent_asin"),
            "rating": rating,
            "timestamp": timestamp
        })

def add_llm_preferences(user, liked, disliked, traits, item_category):
    sem = user.setdefault("semantic_preferences", {})
    cat = sem.setdefault(item_category, {"liked": [], "disliked": [], "traits": []})

    def add_unique(lst, values):
        for v in values:
            if v not in lst:
                lst.append(v)
                if len(lst) > MAX_PREFERENCES_PER_CATEGORY:
                    lst.pop(0)

    add_unique(cat["liked"], liked)
    add_unique(cat["disliked"], disliked)
    add_unique(cat["traits"], traits)

# ---------- PROCESS USER ----------
def process_user(uid, user_reviews, category):
    print(f"🧠 Processing user {uid} with {len(user_reviews)} reviews…")
    user = {
        "user_id": uid,
        "long_term_preferences": {"categories": {}},
        "recent_memory": deque(maxlen=MAX_RECENT),
        "semantic_preferences": {},
    }

    # Aggregate all reviews into one prompt
    full_text = "\n".join(f"{safe_get(r,'title','')} {safe_get(r,'text','')}" for r in user_reviews)
    liked, disliked, traits = extract_preferences_from_reviews(full_text)

    for r in user_reviews:
        update_user_profile(user, r, category)
    add_llm_preferences(user, liked, disliked, traits, category)

    return uid, user

# ---------- BUILD PER-CATEGORY PROFILES ----------
def build_user_profiles_per_category():
    print("🏗️ Building user profiles with optimized LLM extraction…")

    for category in category_files:
        reviews_by_user = defaultdict(list)
        file_path = reviews_path / category

        with open(file_path, "rb") as f:
            reviews_read = 0
            for line in tqdm(f, desc=f"📄 Reading {category}", unit="reviews"):
                if TEST_MODE and reviews_read >= MAX_TEST_REVIEWS:
                    break
                review = orjson.loads(line)
                reviews_read += 1
                uid = safe_get(review, "user_id")
                if not uid:
                    continue
                reviews_by_user[uid].append(review)

        users = SortedDict()

        with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            futures = {
                executor.submit(process_user, uid, user_reviews, category.replace(".jsonl", "")): uid
                for uid, user_reviews in reviews_by_user.items()
            }

            for future in tqdm(as_completed(futures), total=len(futures), desc="🧠 Processing users"):
                uid, user = future.result()
                users[uid] = user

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

        print(f"✅ Saved → {out_file}")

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
            tgt = merged["semantic_preferences"].setdefault(cat, {"liked": [], "disliked": [], "traits": []})
            for a in pref["liked"]:
                if a not in tgt["liked"]:
                    tgt["liked"].append(a)
            for a in pref["disliked"]:
                if a not in tgt["disliked"]:
                    tgt["disliked"].append(a)
            for a in pref.get("traits", []):
                if a not in tgt["traits"]:
                    tgt["traits"].append(a)

    seen = set()
    deduped = []
    for x in merged["recent_memory"]:
        key = (x["item_id"], x.get("timestamp", 0))
        if key not in seen:
            seen.add(key)
            deduped.append(x)
    merged["recent_memory"] = sorted(deduped, key=lambda x: x.get("timestamp", 0), reverse=True)[:MAX_RECENT]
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
    print(f"📁 Output → {output_file}")

# ---------- ENTRY POINT ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimized LLM User Profile Builder (Qwen3 via Ollama)")
    parser.add_argument("--mode", choices=["users", "merge", "all"], default="all")
    args = parser.parse_args()
    if args.mode in ["users", "all"]:
        build_user_profiles_per_category()
    if args.mode in ["merge", "all"]:
        merge_user_profiles()
