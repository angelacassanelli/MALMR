import pathlib
import orjson
import json
import time
import argparse
import heapq
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from sortedcontainers import SortedDict
from tqdm import tqdm
from ollama import chat
import pandas as pd
import os
from huggingface_hub import InferenceClient
import re

"""
User profile builder with LLM-based preference extraction (Ollama).

Pipeline:
1) External sort per category to group reviews by user_id.
2) Build per-category user profiles + LLM preference traits.
3) Merge per-category profiles into a global user profile file.

Features:
- One LLM call per user per category
- Token-aware truncation
- Deduplicated traits
- Global merge across categories

Notes:
- By default, reviews are filtered to (user_id, item_id) pairs present in the train set
  to avoid leakage. Disable with --no-train-filter if needed.
- Users are loaded from USERS_FILES by default; passing --users-file overrides the list.
- Write mode:
  - incremental (default): process only users missing from user_profiles.jsonl and append them.
  - override: rebuild outputs from scratch.

Run:
- Incremental (default) with default USERS_FILES:
  python3 scripts/utils/data_builders/build_user_profiles.py --mode all

- Incremental with custom user files (recommended for ad-hoc additions):
  python3 scripts/utils/data_builders/build_user_profiles.py \
    --mode all \
    --users-file data/processed/users_with_least_popular_recommendations_itemknn.tsv \
    --users-file data/processed/users_with_least_popular_recommendations_userknn.tsv

- Full rebuild (override):
  python3 scripts/utils/data_builders/build_user_profiles.py \
    --mode all \
    --write-mode override
"""

# =========================
# PATHS
# =========================
REVIEWS_PATH = pathlib.Path("data/raw/reviews_5core")
CATEGORY_PROFILES_DIR = pathlib.Path("data/processed/user_profiles_per_category")
LLM_OUTPUTS_DIR = pathlib.Path("data/processed/user_preference_traits")
FINAL_OUTPUT_FILE = pathlib.Path("data/processed/user_profiles.jsonl")
SORTED_REVIEWS_DIR = pathlib.Path("data/processed/sorted_reviews")
TRAIN_INTERACTIONS_FILE = pathlib.Path("data/recommendations/user_item_ratings_train.tsv")

CATEGORY_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
LLM_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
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
RANDOM_SEED = 42
CATEGORY_WORKERS = 6  # Max concurrent categories processed in parallel (1-6).

TEST_MODE = False  # When True, stop after MAX_TEST_REVIEWS per category.
# When True (and not TEST_MODE), process only:
# - all users listed in SAMPLED_USERS_FILE (e.g., 100 users), plus
# - EXTRA_USERS_PER_CATEGORY random users per category (excluded from sampled set).
# The final processed count per category can be < (100 + EXTRA_USERS_PER_CATEGORY)
# because some users may have no reviews in that category.
USE_SAMPLED_USERS = True
USE_TRAIN_FILTER = True  # Filter reviews by (user_id, item_id) present in train.
WRITE_MODE = "incremental"  # "override" or "incremental"
USERS_FILES = [
    pathlib.Path("data/processed/user_quartiles_sampled.tsv"),
    pathlib.Path("data/processed/users_with_least_popular_interactions_n100.tsv"),
    pathlib.Path("data/processed/users_with_least_popular_interactions_n500.tsv"),
]

LLM_BACKEND = "ollama"  # "ollama" or "huggingface".

OLLAMA_MODEL = "qwen3:0.6b"  # Ollama model name for local LLM inference.
OLLAMA_NUM_CTX = 40960  # Ollama context size.

HF_MODEL_ID = "Qwen/Qwen3-1.7B"  # Hugging Face model id.
HF_TOKEN = "HUGGINGFACEHUB_API_TOKEN"  # Env var name for HF API token.
HF_MAX_TOKENS = 4096 # Max tokens for Hugging Face generation.

MAX_ESTIMATED_TOKENS = 3000  # Target LLM input budget (approx tokens).
MAX_RECENT_REVIEWS = 25  # Only keep the N most recent reviews per user for LLM input.
MAX_TRAITS_PER_CATEGORY = 10  # Max traits persisted per category in the profile.
MAX_LLM_ITEMS = 10  # Max liked/disliked/traits items saved from LLM output.
MAX_RECENT_INTERACTIONS = 10  # Cap for stored recent interactions per user.
MAX_TEST_REVIEWS = 100  # Review limit per category in TEST_MODE.
LOG_EVERY_N_USERS = 10  # Emit a progress log every N processed users.
EXTRA_USERS_PER_CATEGORY = 0  # Extra random users per category (excluded from sampled set).
SORT_CHUNK_SIZE = 200000  # Reviews per chunk during external sort (RAM vs. speed).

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


def estimate_tokens(text: str) -> int:
    """Rough token estimate used for truncation heuristics."""
    return max(1, len(text) // 4)


def deduplicate_and_limit(values, max_items):
    """Deduplicate a list while preserving order and cap its length."""
    seen = set()
    out = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
        if len(out) >= max_items:
            break
    return out

def log(msg):
    """Log via tqdm to avoid clobbering progress bars."""
    tqdm.write(msg)


def load_train_pairs(path: pathlib.Path):
    """Load (user_id, item_id) pairs from train TSV to avoid leakage."""
    if not path.exists():
        raise FileNotFoundError(f"❌ Train interactions file not found: {path}")
    pairs = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            pairs.add((parts[0], parts[1]))
    return pairs


def load_existing_profile_user_ids(path: pathlib.Path):
    """Load user_ids already present in the global profiles output."""
    if not path.exists():
        return set()
    users = set()
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            u = orjson.loads(line)
            uid = u.get("user_id")
            if uid:
                users.add(str(uid))
    return users


def call_ollama(prompt):
    """Call Ollama chat and return the raw content string."""
    response = chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={
            "num_ctx": OLLAMA_NUM_CTX
        }
    )
    return response.message.content.strip()


_HF_CLIENT = None


def call_huggingface(prompt):
    """Call Hugging Face via InferenceClient and return the generated text."""
    global _HF_CLIENT
    token = os.environ.get(HF_TOKEN)
    if not token:
        raise RuntimeError(f"Missing env var {HF_TOKEN} for Hugging Face API token")
    if _HF_CLIENT is None:
        _HF_CLIENT = InferenceClient(api_key=token)

    completion = _HF_CLIENT.chat.completions.create(
        model=HF_MODEL_ID,
        messages=[
            {
                "role": "system",
                "content": "Return JSON only. Do not include analysis, reasoning, or <think>. /no_think"
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=HF_MAX_TOKENS,
        temperature=0.0,
    )
    if completion and completion.choices:
        message = completion.choices[0].message
        content = getattr(message, "content", None)
        if content:
            return str(content).strip()
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning:
            log("⚠️ Hugging Face returned reasoning_content instead of content")
            return str(reasoning).strip()
        log("❌ Hugging Face returned empty content")
    return ""


def _extract_json_block(text):
    """Best-effort extraction of a JSON object from a text blob."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start:end + 1]


def _strip_think_blocks(text):
    """Remove <think>...</think> blocks from model output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _sanitize_json_text(text):
    """Try to repair common JSON issues (e.g., trailing commas)."""
    return re.sub(r",\s*([}\]])", r"\1", text)


def call_llm(prompt):
    """Dispatch LLM calls to the configured backend."""
    if LLM_BACKEND == "ollama":
        return call_ollama(prompt)
    if LLM_BACKEND == "huggingface":
        return call_huggingface(prompt)
    raise ValueError(f"Unsupported LLM_BACKEND: {LLM_BACKEND}")

_REVIEW_SEQ = 0

def push_recent_review(heap, review, max_items):
    """Keep only the most recent reviews by timestamp in a fixed-size min-heap."""
    global _REVIEW_SEQ
    ts = safe_get(review, "timestamp", 0)
    _REVIEW_SEQ += 1
    # Tie-breaker avoids dict comparison when timestamps are equal.
    item = (ts, _REVIEW_SEQ, review)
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

def ensure_sorted_reviews(in_path, out_path, chunk_size, position=0):
    """External sort reviews by user_id and cache the sorted file on disk."""
    if out_path.exists():
        log(f"📌 Using cached sorted file: {out_path.name}")
        return out_path

    tmp_dir = out_path.parent / f".tmp_{out_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chunk_files = []

    with open(in_path, "rb") as f:
        chunk = []
        for line in tqdm(f, desc=f"Pre-sorting {in_path.name}", unit="reviews",
                         mininterval=0.5, smoothing=0.3, position=position):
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
                  mininterval=0.5, smoothing=0.3, position=position) as pbar:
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


def load_sampled_users(sampled_users_file):
    """Load user_ids from a TSV with header (must include user_id)."""
    df = pd.read_csv(sampled_users_file, sep="\t")
    if "user_id" not in df.columns:
        raise ValueError("sampled_users_file must include a 'user_id' column")
    return set(df["user_id"].astype(str).tolist())


def sample_extra_users(sorted_reviews_path, sampled_users_set, n_extra, seed):
    """Reservoir sample extra users from a category, excluding sampled_users_set."""
    if n_extra <= 0:
        return set()
    rng = random.Random(seed)
    reservoir = []
    seen = 0
    last_uid = None

    with open(sorted_reviews_path, "rb") as f:
        for line in f:
            review = orjson.loads(line)
            uid = safe_get(review, "user_id")
            if not uid or uid == last_uid:
                continue
            last_uid = uid
            if uid in sampled_users_set:
                continue
            seen += 1
            if len(reservoir) < n_extra:
                reservoir.append(uid)
            else:
                j = rng.randint(1, seen)
                if j <= n_extra:
                    reservoir[j - 1] = uid

    return set(reservoir)
# =========================
# TRUNCATION
# =========================
def truncate_reviews_to_token_limit(reviews, max_tokens, user_id=None):
    """
    Truncate aggregated reviews to fit within the token limit.

    Notes:
    1. Reviews are sorted by timestamp descending (most recent first) so older reviews
       are dropped first when exceeding the token limit.
    2. If adding a review would exceed the token limit, the review is skipped entirely.
    3. Each review text is formed as "title + text" (if present).

    Returns:
        - full_text (str): concatenated reviews within the token limit
        - num_selected (int): number of reviews included
    """
    selected_texts = []
    current_chars = 0
    max_chars = max_tokens * 4

    reviews_sorted = sorted(
        reviews,
        key=lambda r: safe_get(r, "timestamp", 0),
        reverse=True
    )

    skipped_reviews = 0
    skipped_tokens = 0

    for r in reviews_sorted:
        text = f"{safe_get(r,'title','')} {safe_get(r,'text','')}".strip()
        if not text:
            continue
        if current_chars + len(text) > max_chars:
            skipped_reviews += 1
            skipped_tokens += estimate_tokens(text)
            continue
        selected_texts.append(text)
        current_chars += len(text)

    selected_texts.reverse()

    if skipped_reviews > 0:
        user_label = f"user {user_id}" if user_id is not None else "unknown user"
        log(
            f"⚠️ Token limit hit for {user_label}: "
            f"kept {len(selected_texts)}/{len(reviews)} reviews "
            f"(~{skipped_tokens} tokens skipped)"
        )

    return "\n".join(selected_texts), len(selected_texts)

# =========================
# LLM CALL
# =========================
def extract_preference_traits(full_text, retries=2, wait=5):
    """Call the LLM and parse liked/disliked/traits, with retries on invalid JSON."""
    
    prompt = f"""You are an AI assistant. Return ONLY valid JSON and nothing else. Do NOT include analysis, reasoning, or <think>.

    You will receive **the most recent reviews written by a single user**, across a specific category. Your task is to analyze the reviews and extract three types of information:

    1. **Liked characteristics**: abstract traits or qualities of items the user appreciated. Ignore brand and specific product names. Focus on what made the user like the items (e.g., design, durability, ease of use).

    2. **Disliked characteristics**: abstract traits or qualities of items the user disliked. Again, ignore brand and specific product names.

    3. **Behavioral and preference traits**: generic patterns, tendencies, or preferences of the user as inferred from their reviews. These are **not linked to specific items**, but capture user habits, taste, or behavioral tendencies.

    Return **JSON ONLY** in this exact format:

    {{
        "liked": [],
        "disliked": [],
        "traits": []
    }}

    **Important**:
    - Each list should contain **short abstract items**, not full sentences.
    - Deduplicate items; do not include duplicates.
    - Focus on recurring patterns, not single isolated opinions.
    - Ignore product names, brands, or other identifying details.

    **Behavioral and preference traits constraints**:
    - Generate **AT MOST 10** liked characteristics.
    - Generate **AT MOST 10** disliked characteristics.
    - Generate **AT MOST 10** behavioral and preference traits.
    - If fewer characteristics or traits are strongly supported by the reviews, generate fewer.
    - **Do NOT invent characteristics or traits** to reach the maximum number.

    **Examples:**

    Reviews by user:
    1. "I love the bright colors and lightweight design of this kitchen utensil. Makes cooking so much easier!"
    2. "This blender stopped working after two weeks. Very disappointed with the durability."
    3. "I usually prefer compact and easy-to-clean gadgets. I appreciate products that save me time in the kitchen."

    Expected JSON output:

    {{
        "liked": ["bright colors", "lightweight design", "easy to clean", "time-saving", "compact design"],
        "disliked": ["poor durability"],
        "traits": ["values convenience", "prefers practical and efficient tools", "enjoys visually appealing items"]
    }}

    Reviews by user:
    1. "The shoes fit perfectly and are extremely comfortable for long walks."
    2. "The material wears out too quickly. Not happy with quality."
    3. "I prefer products that combine style with comfort."

    Expected JSON output:

    {{
        "liked": ["comfortable", "good fit", "stylish", "durable for long use"],
        "disliked": ["low-quality material", "short lifespan"],
        "traits": ["prioritizes comfort", "values style and aesthetics", "careful about durability"]
    }}

    **Now, analyze the following user reviews and return the JSON with liked, disliked, and behavioral/preference traits.**

    Reviews:
    {full_text}
    """

    for attempt in range(1, retries + 1):
        try:
            content = call_llm(prompt)
            if not content:
                log(f"❌ LLM empty response (attempt {attempt}/{retries})")
                time.sleep(wait)
                continue

            try:
                cleaned = _strip_think_blocks(content)
                data = json.loads(_sanitize_json_text(cleaned))
            except Exception as e_json:
                extracted = _extract_json_block(_strip_think_blocks(content))
                if extracted:
                    try:
                        data = json.loads(_sanitize_json_text(extracted))
                        liked = deduplicate_and_limit(data.get("liked", []), MAX_LLM_ITEMS)
                        disliked = deduplicate_and_limit(data.get("disliked", []), MAX_LLM_ITEMS)
                        traits = deduplicate_and_limit(data.get("traits", []), MAX_LLM_ITEMS)
                        return liked, disliked, traits
                    except Exception:
                        pass
                if "{" in content and "}" not in content:
                    log("⚠️ LLM output looks truncated (no closing JSON brace); consider increasing HF_MAX_TOKENS")
                snippet = content[:200].replace("\n", " ")
                log(f"⚠️ JSON parse error (attempt {attempt}/{retries}): {e_json} | snippet: {snippet}")
                time.sleep(wait)
                continue

            liked = deduplicate_and_limit(data.get("liked", []), MAX_LLM_ITEMS)
            disliked = deduplicate_and_limit(data.get("disliked", []), MAX_LLM_ITEMS)
            traits = deduplicate_and_limit(data.get("traits", []), MAX_LLM_ITEMS)
            return liked, disliked, traits

        except Exception as e_llm:
            log(f"❌ LLM call error (attempt {attempt}/{retries}): {e_llm}")
            time.sleep(wait)

    log("❌ LLM failed after retries")
    return [], [], []

# =========================
# PROCESS SINGLE USER
# =========================
def process_user(user_id, reviews, category, rating_sum, rating_count):
    """Build a per-category user profile and LLM traits from recent reviews."""
    num_reviews = len(reviews)
    full_text, _ = truncate_reviews_to_token_limit(reviews, MAX_ESTIMATED_TOKENS, user_id=user_id)
    if num_reviews == 0:
        log(f"⚠️ User {user_id} has no usable reviews in {category}. Skipping LLM.")
        liked, disliked, traits = [], [], []
    else:
        liked, disliked, traits = extract_preference_traits(full_text)

    user = {
        "user_id": user_id,
        "long_term_preferences": {"categories": {}},
        "recent_interactions": deque(maxlen=MAX_RECENT_INTERACTIONS),
        "preference_traits": {}
    }

    stats = user["long_term_preferences"]["categories"].setdefault(
        category, {"avg_rating": None, "num_ratings": 0}
    )
    if rating_count > 0:
        stats["avg_rating"] = rating_sum / rating_count
        stats["num_ratings"] = rating_count

    reviews_sorted = sorted(reviews, key=lambda r: safe_get(r, "timestamp", 0))
    for r in reviews_sorted:
        rating = safe_get(r, "rating")
        if not isinstance(rating, (int, float)):
            rating = None
        timestamp = safe_get(r, "timestamp")
        if timestamp is not None and rating is not None and safe_get(r, "parent_asin"):
            user["recent_interactions"].append({
                "item_id": safe_get(r, "parent_asin"),
                "rating": rating,
                "timestamp": timestamp
            })

    user["preference_traits"][category] = deduplicate_and_limit(traits, MAX_TRAITS_PER_CATEGORY)

    llm_record = {
        "user_id": user_id,
        "category": category,
        "liked": liked,
        "disliked": disliked,
        "traits": traits,
    }

    return user_id, user, llm_record

# =========================
# BUILD PROFILES PER CATEGORY
# =========================
def _process_single_category(category_file, sampled_users=None, extra_users_per_category=0,
                             extra_seed=0, position=0, train_pairs=None, write_mode="override"):
    """
    Process one category and optionally filter to a target user set.

    If sampled_users is provided (non-test mode only), we process:
    - all sampled users in this category, plus
    - extra_users_per_category random users from this category
      (excluding sampled users).
    """
    category = category_file.replace(".jsonl", "")
    log(f"\n📂 Category: {category}")
    if TEST_MODE:
        log(f"⚠️ TEST_MODE active: limit {MAX_TEST_REVIEWS} reviews per category")

    raw_path = REVIEWS_PATH / category_file
    sorted_path = SORTED_REVIEWS_DIR / category_file
    path = ensure_sorted_reviews(raw_path, sorted_path, SORT_CHUNK_SIZE, position=position)
    extra_users = set()
    if sampled_users is not None and extra_users_per_category > 0 and not TEST_MODE:
        extra_users = sample_extra_users(
            path,
            sampled_users,
            extra_users_per_category,
            seed=extra_seed,
        )
        log(f"🎲 Extra users sampled for {category}: {len(extra_users)}")
    allowed_users = None
    if sampled_users is not None and not TEST_MODE:
        allowed_users = sampled_users | extra_users

    profiles_path = CATEGORY_PROFILES_DIR / f"user_profiles_{category}.jsonl"
    llm_path = LLM_OUTPUTS_DIR / f"user_preference_traits_{category}.jsonl"

    file_mode = "ab" if write_mode == "incremental" else "wb"
    with open(profiles_path, file_mode) as profiles_f, open(llm_path, file_mode) as llm_f:
        processed_users = 0
        current_uid = None
        current_heap = []
        current_rating_sum = 0.0
        current_rating_count = 0
        keep_current = True
        category_users_seen = 0
        allowed_users_seen = 0

        with open(path, "rb") as f:
            for i, line in enumerate(tqdm(f, desc=f"Reading reviews for {category}", unit="reviews",
                                         mininterval=0.5, smoothing=0.3, position=position)):
                if TEST_MODE and i >= MAX_TEST_REVIEWS:
                    break
                review = orjson.loads(line)
                uid = safe_get(review, "user_id")
                if not uid:
                    continue
                if current_uid is None:
                    current_uid = uid
                    keep_current = allowed_users is None or uid in allowed_users
                    category_users_seen += 1
                    if allowed_users is not None and uid in allowed_users:
                        allowed_users_seen += 1
                if uid != current_uid:
                    if keep_current:
                        reviews = [r for _, _, r in current_heap]
                        uid_out, user, llm_record = process_user(
                            current_uid, reviews, category, current_rating_sum, current_rating_count
                        )
                        user["recent_interactions"] = sorted(
                            list(user["recent_interactions"]),
                            key=lambda x: x["timestamp"],
                            reverse=True
                        )
                        profiles_f.write(orjson.dumps(stringify_keys(user)) + b"\n")
                        llm_f.write(orjson.dumps(llm_record) + b"\n")
                        processed_users += 1
                        if processed_users % LOG_EVERY_N_USERS == 0:
                            log(f"✅ Processed {processed_users} users for {category}")
                    current_uid = uid
                    current_heap = []
                    current_rating_sum = 0.0
                    current_rating_count = 0
                    keep_current = allowed_users is None or uid in allowed_users
                    category_users_seen += 1
                    if allowed_users is not None and uid in allowed_users:
                        allowed_users_seen += 1
                if keep_current:
                    parent_asin = safe_get(review, "parent_asin")
                    if train_pairs is not None:
                        if not parent_asin or (uid, parent_asin) not in train_pairs:
                            continue
                    push_recent_review(current_heap, review, MAX_RECENT_REVIEWS)
                    rating = safe_get(review, "rating")
                    if isinstance(rating, (int, float)):
                        current_rating_sum += rating
                        current_rating_count += 1

        if current_uid is not None:
            if keep_current:
                reviews = [r for _, _, r in current_heap]
                uid_out, user, llm_record = process_user(
                    current_uid, reviews, category, current_rating_sum, current_rating_count
                )
                user["recent_interactions"] = sorted(
                    list(user["recent_interactions"]),
                    key=lambda x: x["timestamp"],
                    reverse=True
                )
                profiles_f.write(orjson.dumps(stringify_keys(user)) + b"\n")
                llm_f.write(orjson.dumps(llm_record) + b"\n")

    log(f"✅ Saved category profiles → {profiles_path}")
    log(f"🧠 Saved LLM outputs → {llm_path}")
    if allowed_users is not None and not TEST_MODE:
        log(
            f"📊 Category stats: {category} processed={processed_users} "
            f"target_in_category={allowed_users_seen} total_users={category_users_seen}"
        )
    else:
        log(f"📊 Category stats: {category} users={processed_users} total_users={category_users_seen}")


def build_profiles_per_category():
    log("🏗️ Building profiles per category...")
    log(f"📚 Categories: {len(CATEGORY_FILES)}")
    workers = max(1, min(6, int(CATEGORY_WORKERS)))
    log(f"🧵 Category workers: {workers}")
    train_pairs = None
    if USE_TRAIN_FILTER:
        log(f"📌 Loading train interactions for filtering: {TRAIN_INTERACTIONS_FILE}")
        train_pairs = load_train_pairs(TRAIN_INTERACTIONS_FILE)
        log(f"✅ Loaded train pairs: {len(train_pairs):,}")
    else:
        log("⚠️ Train filter disabled: using all reviews (possible leakage)")
    sampled_users = None
    if USE_SAMPLED_USERS and not TEST_MODE:
        users_files = USERS_FILES
        sampled_users = set()
        for p in users_files:
            loaded = load_sampled_users(p)
            sampled_users |= loaded
            log(f"🎯 Users loaded: {len(loaded)} from {p}")
        log(f"✅ Union users: {len(sampled_users)}")

        if WRITE_MODE == "incremental":
            existing_users = load_existing_profile_user_ids(FINAL_OUTPUT_FILE)
            before = len(sampled_users)
            sampled_users -= existing_users
            log(f"♻️ Incremental mode: existing users in global profiles: {len(existing_users)}")
            log(f"♻️ Incremental mode: target new users = {len(sampled_users)} (from {before})")
    elif USE_SAMPLED_USERS and TEST_MODE:
        log("⚠️ USE_SAMPLED_USERS ignored because TEST_MODE is active")

    if WRITE_MODE == "incremental" and sampled_users is None:
        raise ValueError("Incremental mode requires sampled users. Enable --use-sampled-users and provide --users-file.")
    if workers == 1:
        for idx, category_file in enumerate(CATEGORY_FILES):
            _process_single_category(
                category_file,
                sampled_users=sampled_users,
                extra_users_per_category=EXTRA_USERS_PER_CATEGORY,
                extra_seed=RANDOM_SEED + idx,
                position=idx,
                train_pairs=train_pairs,
                write_mode=WRITE_MODE,
            )
        return None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = [(idx, category_file) for idx, category_file in enumerate(CATEGORY_FILES)]
        list(executor.map(
            lambda x: _process_single_category(
                x[1],
                sampled_users=sampled_users,
                extra_users_per_category=EXTRA_USERS_PER_CATEGORY,
                extra_seed=RANDOM_SEED + x[0],
                position=x[0],
                train_pairs=train_pairs,
                write_mode=WRITE_MODE,
            ),
            tasks,
        ))

    return None

# =========================
# MERGE GLOBAL PROFILES
# =========================
def merge_user_profiles(category_user_profiles):
    log("\n🔗 Merging all categories into global profiles...")
    merged_users = SortedDict()

    for category, users in category_user_profiles.items():
        for uid, u in users.items():
            if uid not in merged_users:
                merged_users[uid] = {
                    "user_id": uid,
                    "long_term_preferences": {"categories": {}},
                    "recent_interactions": [],
                    "preference_traits": {}
                }

            merged_user = merged_users[uid]

            for cat, stats in u["long_term_preferences"]["categories"].items():
                merged_user["long_term_preferences"]["categories"][cat] = stats

            merged_user["preference_traits"][category] = deduplicate_and_limit(
                u.get("preference_traits", {}).get(category, []),
                MAX_TRAITS_PER_CATEGORY
            )

            merged_user["recent_interactions"].extend(u.get("recent_interactions", []))

    for u in tqdm(merged_users.values(), desc="Deduplicating & sorting recent interactions",
                  unit="users", mininterval=0.5, smoothing=0.3):
        seen = set()
        deduped = []
        for x in u["recent_interactions"]:
            key = (x["item_id"], x.get("timestamp", 0))
            if key not in seen:
                seen.add(key)
                deduped.append(x)
        u["recent_interactions"] = sorted(deduped, key=lambda x: x.get("timestamp", 0),
                                         reverse=True)[:MAX_RECENT_INTERACTIONS]

    if WRITE_MODE == "incremental" and FINAL_OUTPUT_FILE.exists():
        existing_users = load_existing_profile_user_ids(FINAL_OUTPUT_FILE)
        appended = 0
        with open(FINAL_OUTPUT_FILE, "ab") as f:
            for u in tqdm(merged_users.values(), desc="Appending new global user profiles", unit="users",
                          mininterval=0.5, smoothing=0.3):
                uid = str(u.get("user_id"))
                if uid in existing_users:
                    continue
                f.write(orjson.dumps(stringify_keys(u)) + b"\n")
                appended += 1
        log(f"🎉 Incremental merge complete → {FINAL_OUTPUT_FILE} (appended {appended} new users)")
    else:
        with open(FINAL_OUTPUT_FILE, "wb") as f:
            for u in tqdm(merged_users.values(), desc="Saving global user profiles", unit="users",
                          mininterval=0.5, smoothing=0.3):
                f.write(orjson.dumps(stringify_keys(u)) + b"\n")
        log(f"🎉 Global merge complete → {FINAL_OUTPUT_FILE}")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    start_time = time.time()

    parser = argparse.ArgumentParser(description="LLM-based User Profile Builder with Global Merge")
    parser.add_argument("--mode", choices=["users", "merge", "all"], default="all")
    parser.add_argument("--llm-backend", choices=["ollama", "huggingface"], default=LLM_BACKEND,
                        help="LLM backend to use (default: ollama).")
    parser.add_argument("--category-workers", type=int, default=CATEGORY_WORKERS,
                        help="Number of parallel category workers (1-6).")
    parser.add_argument("--use-sampled-users", action="store_true", default=USE_SAMPLED_USERS,
                        help="Use users from input TSVs (non-test only).")
    parser.add_argument("--users-file", action="append", default=None,
                        help="TSV file(s) with header including user_id. Can be passed multiple times.")
    parser.add_argument("--extra-users-per-category", type=int, default=EXTRA_USERS_PER_CATEGORY,
                        help="Extra random users per category (excluded from sampled set).")
    parser.add_argument("--extra-users-seed", type=int, default=RANDOM_SEED,
                        help="Random seed for extra users sampling.")
    parser.add_argument("--use-train-filter", dest="use_train_filter", action="store_true", default=USE_TRAIN_FILTER,
                        help="Filter reviews by train interactions (default: enabled).")
    parser.add_argument("--no-train-filter", dest="use_train_filter", action="store_false",
                        help="Disable train filter (may cause leakage).")
    parser.add_argument("--write-mode", choices=["override", "incremental"], default=WRITE_MODE,
                        help="override: rebuild outputs; incremental: append only missing users.")
    args = parser.parse_args()

    LLM_BACKEND = args.llm_backend
    log(f"🤖 LLM backend: {LLM_BACKEND}")
    if LLM_BACKEND == "huggingface":
        log(f"🧠 LLM model: {HF_MODEL_ID}")
    else:
        log(f"🧠 LLM model: {OLLAMA_MODEL}")
    CATEGORY_WORKERS = max(1, min(6, int(args.category_workers)))
    USE_SAMPLED_USERS = bool(args.use_sampled_users)
    EXTRA_USERS_PER_CATEGORY = max(0, int(args.extra_users_per_category))
    RANDOM_SEED = int(args.extra_users_seed)
    USE_TRAIN_FILTER = bool(args.use_train_filter)
    WRITE_MODE = args.write_mode
    if args.users_file:
        USERS_FILES = [pathlib.Path(p) for p in args.users_file]
    log(f"🧵 Category workers: {CATEGORY_WORKERS}")
    log(f"💾 Write mode: {WRITE_MODE}")
    if (USE_SAMPLED_USERS and not TEST_MODE):
        log("👥 User filter enabled")
        for p in USERS_FILES:
            log(f"🧩 Using users from: {p}")
    else:
        log("👥 User filter disabled: processing all users")
    if USE_SAMPLED_USERS and not TEST_MODE and EXTRA_USERS_PER_CATEGORY > 0:
        log(f"🎲 Extra users per category: {EXTRA_USERS_PER_CATEGORY} (seed={RANDOM_SEED})")

    category_profiles = None
    if args.mode in ["users", "all"]:
        category_profiles = build_profiles_per_category()

    if args.mode in ["merge", "all"]:
        if category_profiles is None:
            category_profiles = {}
            for category_file in CATEGORY_FILES:
                category = category_file.replace(".jsonl", "")
                path = CATEGORY_PROFILES_DIR / f"user_profiles_{category}.jsonl"
                users = SortedDict()
                with open(path, "rb") as f:
                    for line in tqdm(f, desc=f"Loading {category} profiles", unit="users",
                                     mininterval=0.5, smoothing=0.3):
                        u = orjson.loads(line)
                        users[u["user_id"]] = u
                category_profiles[category] = users

        merge_user_profiles(category_profiles)

    end_time = time.time()
    elapsed = end_time - start_time
    
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60

    log(f"\n⏳ Total execution time: {hours}h {minutes}m {seconds:.2f}s")
