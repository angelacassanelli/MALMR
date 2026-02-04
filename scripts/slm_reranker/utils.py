import random
import pandas as pd
from collections import defaultdict
import json
import re


def format_duration(seconds: float) -> str:
    """Return a human-readable duration string (h m s)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0 or hours > 0:
        parts.append(f"{minutes}m")
    parts.append(f"{secs:.2f}s")

    return " ".join(parts)


def extract_ranked_items_from_text(text: str, max_items: int):
    """
    Extract ranked item_ids from a free-form LLM response.
    Supports JSON lists/objects or raw text with item IDs (ASIN-like).
    """
    if not text:
        return []

    # 1) Try to extract from ```json ... ``` blocks
    code_blocks = re.findall(r"```json\\s*([\\s\\S]*?)```", text, flags=re.IGNORECASE)
    for block in code_blocks:
        try:
            data = json.loads(block)
            if isinstance(data, list):
                return [str(x) for x in data][:max_items]
            if isinstance(data, dict):
                for key in ["items", "ranking", "ranked_items", "list"]:
                    if key in data and isinstance(data[key], list):
                        return [str(x) for x in data[key]][:max_items]
        except Exception:
            pass

    # 2) Try to parse the first JSON-like list in text
    list_match = re.search(r"\\[[\\s\\S]*\\]", text)
    if list_match:
        list_text = list_match.group(0)
        try:
            data = json.loads(list_text)
            if isinstance(data, list):
                return [str(x) for x in data][:max_items]
        except Exception:
            pass

    # 3) Fallback: extract ASIN-like tokens (10 chars, alnum, uppercase only)
    items = re.findall(r"\\b[A-Z0-9]{10}\\b", text)
    seen = set()
    ordered = []
    for it in items:
        if it not in seen:
            seen.add(it)
            ordered.append(it)
        if len(ordered) >= max_items:
            break
    return ordered


def extract_items_for_sampled_users(file_path, n_users, n_input_items):
    """
    Sample random users from a TSV file and return their items as comma-separated strings.

    For each sampled user, up to `n_input_items` items are returned while preserving
    the original order in the file. If a user has fewer items than requested,
    all available items are used and a warning is printed.

    Args:
        file_path (str or Path): Path to the TSV file (no header, at least user and item columns).
        n_users (int): Number of random users to sample.
        n_input_items (int): Maximum number of items to return per user.

    Returns:
        dict: Mapping {user_id: "item1, item2, ..."}.
    """
    user_items = defaultdict(list)
    
    # Read the file and populate user -> items
    with open(file_path, "r", encoding="utf-8") as f:
        skipped = 0
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                skipped += 1
                continue
            user, item = parts[0], parts[1]
            user_items[user].append(item)
        
        if skipped:
            print(f"⚠️ Skipped {skipped} malformed lines in {file_path}")

    # Randomly sample users
    sampled_users = random.sample(list(user_items.keys()), min(n_users, len(user_items)))

    # Convert lists of items to comma-separated strings and add counts
    sampled_data = {}
    for user in sampled_users:
        items = user_items[user]
        total_items = len(items)

        if total_items < n_input_items:
            print(f"⚠️ Requested {n_input_items} but user {user} has only {total_items} items: using all available items")
            items_for_user = items
        else:
            items_for_user = items[:n_input_items]

        print(f"🔍 User {user}: {len(items_for_user)} items")
        sampled_data[user] = ", ".join(items_for_user)

    return sampled_data


def extract_items_for_sampled_users_from_quartiles(recommendations_file, sampled_users_file, n_input_items):
    """
    Extract items for the users listed in a sampled quartiles file (no extra sampling).

    Args:
        recommendations_file (str or Path): Path to recommendations TSV (no header, columns: user_id, item_id, ...).
        sampled_users_file (str or Path): TSV with columns ['user_id', 'quartile', 'num_ratings'].
        n_input_items (int): Maximum number of items to return per user.

    Returns:
        dict: Mapping {user_id: "item1, item2, ..."}.
    """
    users_df = pd.read_csv(sampled_users_file, sep="\t")
    if "user_id" not in users_df.columns:
        raise ValueError("sampled_users_file must contain a 'user_id' column")

    sampled_users = users_df["user_id"].astype(str).unique().tolist()
    sampled_users_set = set(sampled_users)
    print(f"📌 Loaded {len(sampled_users_set)} sampled users from {sampled_users_file}")

    user_items = defaultdict(list)
    with open(recommendations_file, "r", encoding="utf-8") as f:
        skipped = 0
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                skipped += 1
                continue
            user, item = parts[0], parts[1]
            if user in sampled_users_set:
                user_items[user].append(item)
    if skipped:
        print(f"⚠️ Skipped {skipped} malformed lines in {recommendations_file}")

    sampled_data = {}
    for user in sampled_users:
        items = user_items.get(user, [])
        total_items = len(items)

        if total_items == 0:
            print(f"⚠️ User {user} not found in recommendations file")
            sampled_data[user] = ""
            continue

        if total_items < n_input_items:
            print(f"⚠️ Requested {n_input_items} but user {user} has only {total_items} items: using all available items")
            items_for_user = items
        else:
            items_for_user = items[:n_input_items]

        print(f"🔍 User {user}: {len(items_for_user)} items")
        sampled_data[user] = ", ".join(items_for_user)

    return sampled_data


def extract_items_for_users_from_quartiles_with_sampling(recommendations_file, sampled_users_file, n_users_per_quartile, n_input_items):
    """    
    Extract items for a random subset of users per quartile from a TSV file.

    Instead of using all users in `sampled_users_file`, this function:
    1️⃣ Reads users with their quartile info.
    2️⃣ Samples `n_users_per_quartile` users randomly from each quartile (seeded for reproducibility).
    3️⃣ Extracts items for those sampled users from `recommendations_file`.

    Args:
        recommendations_file (str or Path): Path to recommendations TSV (no header, columns: user_id, item_id, ...).
        sampled_users_file (str or Path): TSV with columns ['user_id', 'quartile', 'num_ratings'].
        n_input_items (int): Maximum number of items to return per user.
        n_users_per_quartile (int): Number of random users to sample from each quartile.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: Mapping {user_id: "item1, item2, ..."}.
    """

    # Load users with quartile info
    users_df = pd.read_csv(sampled_users_file, sep="\t")
    print(f"📌 Loaded {len(users_df)} users with quartile info")

    # Sample n users per quartile
    sampled_users = []
    for q in sorted(users_df['quartile'].unique()):
        quartile_users = users_df[users_df['quartile'] == q]['user_id'].tolist()
        n_sample = min(n_users_per_quartile, len(quartile_users))
        sampled_users_q = random.sample(quartile_users, n_sample)
        sampled_users.extend(sampled_users_q)
        print(f"🎯 Quartile {q}: sampled {n_sample} users")

    sampled_users_set = set(sampled_users)
    print(f"✅ Total sampled users: {len(sampled_users_set)}")

    # Read recommendations file and extract items only for sampled users
    user_items = defaultdict(list)
    with open(recommendations_file, "r", encoding="utf-8") as f:
        skipped = 0
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                skipped += 1
                continue
            user, item = parts[0], parts[1]
            if user in sampled_users_set:
                user_items[user].append(item)
    if skipped:
        print(f"⚠️ Skipped {skipped} malformed lines in {recommendations_file}")

    # Convert lists of items to comma-separated strings, limit to n_input_items
    sampled_data = {}
    for user in sampled_users_set:
        items = user_items.get(user, [])
        total_items = len(items)

        if total_items == 0:
            print(f"⚠️ User {user} not found in recommendations file")
            sampled_data[user] = ""
            continue

        if total_items < n_input_items:
            print(f"⚠️ Requested {n_input_items} but user {user} has only {total_items} items: using all available items")
            items_for_user = items
        else:
            items_for_user = items[:n_input_items]

        print(f"🔍 User {user}: {len(items_for_user)} items")
        sampled_data[user] = ", ".join(items_for_user)

    return sampled_data
