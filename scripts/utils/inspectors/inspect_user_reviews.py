import pathlib
import orjson
from collections import defaultdict
from tqdm import tqdm  # ✅ import tqdm

"""
User Review Statistics Analyzer (RAM-Optimized)

This script reads user reviews per category and calculates:
- Number of unique users per category
- Number of users whose estimated token count exceeds a given threshold

Token estimation matches the method used in the original user profile script.
The implementation avoids building large strings in memory.
"""

# ===== PATHS AND FILES =====
REVIEWS_PATH = pathlib.Path("data/raw/reviews_5core")
CATEGORY_FILES = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

# ===== PARAMETERS =====
TEST_MODE = False
MAX_TEST_REVIEWS = 10
TOKEN_THRESHOLD = 2500

# ===== UTILITY FUNCTIONS =====
def safe_get(d, key, default=None):
    """
    Safely get a value from a dictionary.
    Returns `default` if the key is missing.
    """
    return d.get(key, default)

def estimate_tokens(text: str) -> int:
    """
    Estimate the number of tokens in a text string.
    Matches the token estimation used in the user profile script.
    """
    return max(1, len(text) // 4)

# ===== MAIN =====
for category_file in CATEGORY_FILES:
    category = category_file.replace(".jsonl", "")
    print(f"\n📂 Category: {category}")

    reviews_by_user = defaultdict(list)
    path = REVIEWS_PATH / category_file

    # ✅ Read file with a progress bar
    with open(path, "rb") as f:
        for i, line in enumerate(tqdm(f, desc=f"Reading {category}", unit="reviews")):
            if TEST_MODE and i >= MAX_TEST_REVIEWS:
                break
            review = orjson.loads(line)
            uid = safe_get(review, "user_id")
            if uid:
                reviews_by_user[uid].append(review)

    # 📊 Number of unique users in this category
    num_unique_users = len(reviews_by_user)
    print(f"👥 Unique users in {category}: {num_unique_users}")

    # 🔢 Count users exceeding token threshold
    users_over_threshold = 0

    for user_reviews in tqdm(
        reviews_by_user.values(),
        desc="Estimating tokens per user",
        unit="users"
    ):
        token_est = 0

        # 🚀 RAM-friendly token estimation (no full_text)
        for r in user_reviews:
            text = f"{safe_get(r,'title','')} {safe_get(r,'text','')}".strip()
            if text:
                token_est += estimate_tokens(text)

            # Optional early stop if threshold is already exceeded
            if token_est > TOKEN_THRESHOLD:
                users_over_threshold += 1
                break

    # ➡️ Final result for the category
    print(
        f"➡️ Users with estimated tokens > {TOKEN_THRESHOLD}: "
        f"{users_over_threshold} / {num_unique_users}"
    )
