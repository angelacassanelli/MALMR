import pathlib
import orjson
import time
import argparse
import heapq
from tqdm import tqdm
from transformers import pipeline

"""
User profile builder with short review summaries.

Features:
- External sort by user_id per category
- Per-category profiles with rating stats and recent interactions
- Global merge across categories
"""

# =========================
# PATHS
# =========================
REVIEWS_PATH = pathlib.Path("data/raw/reviews_5core")
CATEGORY_PROFILES_DIR = pathlib.Path("data/processed/user_profiles_per_category")
FINAL_OUTPUT_FILE = pathlib.Path("data/processed/user_profiles.jsonl")
SORTED_REVIEWS_DIR = pathlib.Path("data/processed/sorted_reviews")

CATEGORY_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
SORTED_REVIEWS_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# CATEGORIES
# =========================
CATEGORY_FILES = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

# =========================
# PARAMETERS
# =========================
MAX_RECENT_INTERACTIONS = 10            # Max recent interactions stored per user.
MAX_RECENT_REVIEWS = 10                 # Max recent reviews per user used for summarization.
SORT_CHUNK_SIZE = 500000                # Reviews per chunk during external sort.
TEST_MODE = True                        # When True, stop after MAX_TEST_REVIEWS per category.
MAX_TEST_REVIEWS = 1000                 # Review limit per category in TEST_MODE.
SUMMARY_MODEL = "facebook/bart-base"    # Hugging Face summarization model.
SUMMARY_MAX_TOKENS = 80                 # Max tokens in the generated summary.
SUMMARY_MIN_TOKENS = 25                 # Min tokens in the generated summary.
SUMMARY_MAX_CHARS = 2000                # Input text cap for summarization.
LOG_EVERY_N_USERS = 100                 # Emit progress log every N users per category.

# =========================
# UTILITIES
# =========================
def safe_get(d, key, default=None):
    """Dictionary get with default value."""
    return d.get(key, default)


def stringify_keys(obj):
    """Recursively convert all dictionary keys to strings."""
    if isinstance(obj, dict):
        return {str(k): stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [stringify_keys(v) for v in obj]
    return obj


def log(msg):
    """Log via tqdm to avoid clobbering progress bars."""
    tqdm.write(msg)

_SUMMARIZER = None

def get_summarizer():
    """Lazily initialize the summarization pipeline."""
    global _SUMMARIZER
    if _SUMMARIZER is None:
        _SUMMARIZER = pipeline("summarization", model=SUMMARY_MODEL, device=0)
    return _SUMMARIZER


def build_review_text(review):
    """Build a compact review text snippet from title and body."""
    title = safe_get(review, "title", "")
    text = safe_get(review, "text", "")
    combined = f"{title} {text}".strip()
    return combined


def push_recent_review_text(heap, review, max_items):
    """Keep only the most recent review texts by timestamp in a fixed-size min-heap."""
    ts = safe_get(review, "timestamp")
    if ts is None:
        return
    text = build_review_text(review)
    if not text:
        return
    item = (ts, text)
    if len(heap) < max_items:
        heapq.heappush(heap, item)
        return
    if ts > heap[0][0]:
        heapq.heapreplace(heap, item)


def summarize_reviews(reviews_heap):
    """Summarize recent reviews into a short, LLM-friendly profile snippet."""
    if not reviews_heap:
        return ""
    recent = sorted(reviews_heap, key=lambda x: x[0], reverse=True)
    text = "\n".join([t for _, t in recent])
    text = text[:SUMMARY_MAX_CHARS]
    summarizer = get_summarizer()
    result = summarizer(
        text,
        max_length=SUMMARY_MAX_TOKENS,
        min_length=SUMMARY_MIN_TOKENS,
        do_sample=False,
    )
    if result and isinstance(result, list):
        return str(result[0].get("summary_text", "")).strip()
    return ""


def push_recent_interaction(heap, review, max_items):
    """Keep only the most recent interactions by timestamp in a fixed-size min-heap."""
    rating = safe_get(review, "rating")
    if not isinstance(rating, (int, float)):
        return
    parent_asin = safe_get(review, "parent_asin")
    if not parent_asin:
        return
    ts = safe_get(review, "timestamp")
    if ts is None:
        return
    item = (ts, {"item_id": parent_asin, "rating": rating, "timestamp": ts})
    if len(heap) < max_items:
        heapq.heappush(heap, item)
        return
    if ts > heap[0][0]:
        heapq.heapreplace(heap, item)


def _read_next_sorted_line(fh):
    """Read the next valid line and return (user_id, line_bytes) or None."""
    while True:
        line = fh.readline()
        if not line:
            return None
        review = orjson.loads(line)
        uid = safe_get(review, "user_id")
        if uid:
            return uid, line


def ensure_sorted_reviews(in_path, out_path, chunk_size):
    """External sort reviews by user_id and cache the sorted file on disk."""
    if out_path.exists():
        return out_path

    tmp_dir = out_path.parent / f".tmp_{out_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chunk_files = []

    with open(in_path, "rb") as f:
        chunk = []
        for line in tqdm(f, desc=f"Pre-sorting {in_path.name}", unit="reviews",
                         mininterval=0.5, smoothing=0.3):
            review = orjson.loads(line)
            uid = safe_get(review, "user_id")
            if not uid:
                continue
            chunk.append((uid, line))
            if len(chunk) >= chunk_size:
                chunk.sort(key=lambda x: x[0])
                chunk_path = tmp_dir / f"chunk_{len(chunk_files)}.jsonl"
                with open(chunk_path, "wb") as cf:
                    for _, raw in chunk:
                        cf.write(raw)
                chunk_files.append(chunk_path)
                chunk = []

        if chunk:
            chunk.sort(key=lambda x: x[0])
            chunk_path = tmp_dir / f"chunk_{len(chunk_files)}.jsonl"
            with open(chunk_path, "wb") as cf:
                for _, raw in chunk:
                    cf.write(raw)
            chunk_files.append(chunk_path)

    with open(out_path, "wb") as out_f:
        heap = []
        handles = []
        for idx, chunk_path in enumerate(chunk_files):
            fh = open(chunk_path, "rb")
            handles.append(fh)
            item = _read_next_sorted_line(fh)
            if item is not None:
                uid, line = item
                heapq.heappush(heap, (uid, idx, line))

        with tqdm(desc=f"Merging sorted chunks for {in_path.name}", unit="reviews",
                  mininterval=0.5, smoothing=0.3) as pbar:
            while heap:
                uid, idx, line = heapq.heappop(heap)
                out_f.write(line)
                pbar.update(1)
                nxt = _read_next_sorted_line(handles[idx])
                if nxt is not None:
                    next_uid, next_line = nxt
                    heapq.heappush(heap, (next_uid, idx, next_line))

        for fh in handles:
            fh.close()

    for chunk_path in chunk_files:
        chunk_path.unlink()
    tmp_dir.rmdir()

    return out_path

# =========================
# PROCESS SINGLE USER
# =========================
def build_user_profile(
    user_id,
    category,
    rating_sum,
    rating_count,
    interactions_heap,
    reviews_heap
):
    """Build a per-category user profile from aggregates and recent interactions."""
    profile = {
        "user_id": user_id,
        "long_term_preferences": {"categories": {}},
        "recent_interactions": [],
        "review_summary": ""
    }

    stats = {"avg_rating": None, "num_ratings": 0}
    if rating_count > 0:
        stats["avg_rating"] = rating_sum / rating_count
        stats["num_ratings"] = rating_count
    profile["long_term_preferences"]["categories"][category] = stats

    profile["recent_interactions"] = sorted(
        [item for _, item in interactions_heap],
        key=lambda x: x["timestamp"],
        reverse=True
    )

    profile["review_summary"] = summarize_reviews(reviews_heap)

    return profile

# =========================
# BUILD PROFILES PER CATEGORY
# =========================
def build_profiles_per_category():
    log("Building profiles per category...")

    for category_file in CATEGORY_FILES:
        category = category_file.replace(".jsonl", "")
        log(f"Category: {category}")

        raw_path = REVIEWS_PATH / category_file
        sorted_path = SORTED_REVIEWS_DIR / category_file
        path = ensure_sorted_reviews(raw_path, sorted_path, SORT_CHUNK_SIZE)

        profiles_path = CATEGORY_PROFILES_DIR / f"user_profiles_{category}.jsonl"
        with open(profiles_path, "wb") as profiles_f:
            current_uid = None
            rating_sum = 0.0
            rating_count = 0
            interactions_heap = []
            reviews_heap = []
            processed_users = 0

            with open(path, "rb") as f:
                for i, line in enumerate(f):
                    if TEST_MODE and i >= MAX_TEST_REVIEWS:
                        break
                    review = orjson.loads(line)
                    uid = safe_get(review, "user_id")
                    if not uid:
                        continue

                    if current_uid is None:
                        current_uid = uid
                    if uid != current_uid:
                        profile = build_user_profile(
                            current_uid,
                            category,
                            rating_sum,
                            rating_count,
                            interactions_heap,
                            reviews_heap
                        )
                        profiles_f.write(orjson.dumps(stringify_keys(profile)) + b"\n")
                        processed_users += 1
                        if processed_users % LOG_EVERY_N_USERS == 0:
                            log(f"Processed {processed_users} users for {category}")
                        current_uid = uid
                        rating_sum = 0.0
                        rating_count = 0
                        interactions_heap = []
                        reviews_heap = []

                    rating = safe_get(review, "rating")
                    if isinstance(rating, (int, float)):
                        rating_sum += rating
                        rating_count += 1
                    push_recent_interaction(interactions_heap, review, MAX_RECENT_INTERACTIONS)
                    push_recent_review_text(reviews_heap, review, MAX_RECENT_REVIEWS)

            if current_uid is not None:
                profile = build_user_profile(
                    current_uid,
                    category,
                    rating_sum,
                    rating_count,
                    interactions_heap,
                    reviews_heap
                )
                profiles_f.write(orjson.dumps(stringify_keys(profile)) + b"\n")
                processed_users += 1

        log(f"Saved category profiles: {profiles_path}")

# =========================
# MERGE GLOBAL PROFILES
# =========================
def merge_user_profiles_streaming():
    log("Merging all categories into global profiles...")

    handles = []
    heap = []

    for idx, category_file in enumerate(CATEGORY_FILES):
        category = category_file.replace(".jsonl", "")
        path = CATEGORY_PROFILES_DIR / f"user_profiles_{category}.jsonl"
        fh = open(path, "rb")
        handles.append(fh)
        line = fh.readline()
        if line:
            user = orjson.loads(line)
            heapq.heappush(heap, (user["user_id"], idx, user))

    def pop_and_advance():
        uid, idx, user = heapq.heappop(heap)
        nxt = handles[idx].readline()
        if nxt:
            nxt_user = orjson.loads(nxt)
            heapq.heappush(heap, (nxt_user["user_id"], idx, nxt_user))
        return uid, user

    with open(FINAL_OUTPUT_FILE, "wb") as out_f:
        with tqdm(desc="Merging global profiles", unit="users",
                  mininterval=0.5, smoothing=0.3) as pbar:
            while heap:
                uid, user = pop_and_advance()
                group = [user]

                while heap and heap[0][0] == uid:
                    _, user2 = pop_and_advance()
                    group.append(user2)

                merged_user = {
                    "user_id": uid,
                    "long_term_preferences": {"categories": {}},
                    "recent_interactions": [],
                    "review_summaries": {}
                }

                for u in group:
                    for cat, stats in u["long_term_preferences"]["categories"].items():
                        existing = merged_user["long_term_preferences"]["categories"].get(cat)
                        if existing and existing.get("num_ratings", 0) > 0 and stats.get("num_ratings", 0) > 0:
                            total_sum = existing["avg_rating"] * existing["num_ratings"]
                            total_sum += stats["avg_rating"] * stats["num_ratings"]
                            total_count = existing["num_ratings"] + stats["num_ratings"]
                            merged_user["long_term_preferences"]["categories"][cat] = {
                                "avg_rating": total_sum / total_count,
                                "num_ratings": total_count
                            }
                        else:
                            merged_user["long_term_preferences"]["categories"][cat] = stats

                    merged_user["recent_interactions"].extend(u.get("recent_interactions", []))
                    summary = u.get("review_summary")
                    if summary:
                        merged_user["review_summaries"][cat] = summary

                seen = set()
                deduped = []
                for x in merged_user["recent_interactions"]:
                    key = (x["item_id"], x.get("timestamp", 0))
                    if key not in seen:
                        seen.add(key)
                        deduped.append(x)
                merged_user["recent_interactions"] = sorted(
                    deduped,
                    key=lambda x: x.get("timestamp", 0),
                    reverse=True
                )[:MAX_RECENT_INTERACTIONS]

                out_f.write(orjson.dumps(stringify_keys(merged_user)) + b"\n")
                pbar.update(1)

    for fh in handles:
        fh.close()

    log(f"Global merge complete: {FINAL_OUTPUT_FILE}")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    start_time = time.time()

    parser = argparse.ArgumentParser(description="User Profile Builder (no LLM)")
    parser.add_argument("--mode", choices=["users", "merge", "all"], default="all")
    args = parser.parse_args()

    if args.mode in ["users", "all"]:
        build_profiles_per_category()

    if args.mode in ["merge", "all"]:
        merge_user_profiles_streaming()

    end_time = time.time()
    elapsed = end_time - start_time

    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60

    log(f"Total execution time: {hours}h {minutes}m {seconds:.2f}s")
