import pathlib, orjson, math, argparse
from collections import deque, defaultdict
from sortedcontainers import SortedDict
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import spacy

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from textblob import TextBlob

"""
User Profiles Builder with Multithreaded Summarization-Based ABSA (Thread-Safe)
- Aggregate reviews per user per category
- Summarize using facebook/bart-large-cnn
- Extract noun phrases + sentiment on summary
- Logs summaries in summary_logs.jsonl
- Multithreading is safe for Hugging Face tokenizers
"""

# ---------- PATHS ----------
reviews_path = pathlib.Path("data/raw/reviews_5core")
users_profiles_dir = pathlib.Path("data/processed/users_profiles_per_category_tssa")
users_profiles_dir.mkdir(parents=True, exist_ok=True)
output_file = pathlib.Path("data/processed/users_profiles_tssa.jsonl")
summary_logs_file = users_profiles_dir / "summary_logs.jsonl"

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
NUM_THREADS = 8

# ---------- TEST MODE ----------
TEST_MODE = True
MAX_TEST_REVIEWS = 100

# ---------- NLP SETUP ----------
print("🧠 Loading spaCy model...")
nlp = spacy.load("en_core_web_md")
# removed spacytextblob
print("✅ spaCy pipeline ready!")

# ---------- HF SUMMARIZER SETUP ----------
print("📚 Loading Hugging Face summarization model...")
summarizer = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")
print("✅ Summarizer ready!")

# ---------- UTILITIES ----------
def safe_get(d, key, default_num=float("nan"), default_str="unknown"):
    STRING_FIELDS = {"parent_asin","item_id","title","store","main_category","user_id"}
    value = d.get(key, None)
    if isinstance(value, (int, float)):
        return value
    elif isinstance(value, str):
        return value
    else:
        return default_str if key in STRING_FIELDS else default_num

def stringify_keys(d):
    if isinstance(d, dict):
        return {str(k): stringify_keys(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [stringify_keys(v) for v in d]
    else:
        return d

# ---------- SUMMARIZATION HELPERS ----------
def prepare_summary_text(user_reviews, tokenizer_thread):
    """Concatenate reviews until 1024-token limit."""
    sorted_reviews = sorted(user_reviews, key=lambda r: safe_get(r, "timestamp", 0), reverse=True)
    total_tokens = 0
    max_tokens = 1024
    included_texts = []
    dropped_count = 0

    for r in sorted_reviews:
        title = safe_get(r, "title", "")
        body = safe_get(r, "text", "")
        text = f"{title} {body}"
        token_count = len(tokenizer_thread.encode(text, truncation=False))
        if total_tokens + token_count <= max_tokens:
            included_texts.append(text)
            total_tokens += token_count
        else:
            dropped_count += 1

    log_info = {"dropped_reviews": dropped_count, "total_reviews": len(user_reviews)}
    return " ".join(included_texts), log_info

def extract_absa_preferences(text):
    liked, disliked = [], []
    if not text.strip():
        return liked, disliked
    doc = nlp(text)
    for chunk in doc.noun_chunks:
        aspect = chunk.text.lower().strip()
        polarity = TextBlob(aspect).sentiment.polarity
        if polarity > 0.15:
            liked.append(aspect)
        elif polarity < -0.15:
            disliked.append(aspect)
    return liked, disliked

# ---------- PROFILE UPDATE HELPERS ----------
def update_user_profile(user, review, item_category):
    rating = safe_get(review, "rating")
    if rating is not None and not math.isnan(rating):
        stats = user["long_term_preferences"]["categories"].setdefault(
            item_category, {"avg_rating": float("nan"), "interaction_count": 0}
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

# ---------- MULTITHREADED USER PROCESSING ----------
def process_user(uid, user_reviews, category):
    """Process a single user in a thread-safe way with per-thread tokenizer."""
    # Each thread creates its own tokenizer
    tokenizer_thread = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")

    def summarize_text_thread(text):
        if not text.strip():
            return ""
        inputs = tokenizer_thread.encode(
            text, return_tensors="pt", truncation=True, max_length=1024
        )
        summary_ids = summarizer.generate(
            inputs, max_length=150, min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True
        )
        return tokenizer_thread.decode(summary_ids[0], skip_special_tokens=True)

    user = {
        "user_id": uid,
        "long_term_preferences": {"categories": {}},
        "recent_memory": deque(maxlen=MAX_RECENT),
        "semantic_preferences": {}
    }

    # Prepare text for summarization
    text_for_summary, log_info = prepare_summary_text(user_reviews, tokenizer_thread)
    summary = summarize_text_thread(text_for_summary)

    # Save summary log
    with open(summary_logs_file, "ab") as log_f:
        log_entry = {
            "user_id": uid,
            "category": category.replace(".jsonl", ""),
            "summary": summary,
            **log_info
        }
        log_f.write(orjson.dumps(log_entry) + b"\n")

    # Extract ABSA on the summary
    liked, disliked = extract_absa_preferences(summary)

    # Update user profile with all reviews
    for r in user_reviews:
        update_user_profile(user, r, category.replace(".jsonl", ""))

    add_preferences_to_user(user, liked, disliked, category.replace(".jsonl", ""))

    return uid, user

# ---------- BUILD PER-CATEGORY PROFILES ----------
def build_user_profiles_per_category():
    print("🏗️ Building user profiles per category with multithreaded summarization ABSA…")

    for category in category_files:
        print(f"\n📂 Processing category file: {category}")
        reviews_by_user = defaultdict(list)
        file_path = reviews_path / category

        # Read reviews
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
                reviews_by_user[uid].append(review)

        users = SortedDict()
        # Multithreaded processing
        with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            futures = {executor.submit(process_user, uid, user_reviews, category): uid
                       for uid, user_reviews in reviews_by_user.items()}

            for future in tqdm(as_completed(futures), total=len(futures), desc="🧠 Processing users"):
                uid, user = future.result()
                users[uid] = user

        # Save per-category user profiles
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
    parser = argparse.ArgumentParser(description="ABSA User Profile Builder (Thread-Safe Summarization)")
    parser.add_argument("--mode", choices=["users", "merge", "all"], default="all")
    args = parser.parse_args()
    if args.mode in ["users", "all"]:
        build_user_profiles_per_category()
    if args.mode in ["merge", "all"]:
        merge_user_profiles()
