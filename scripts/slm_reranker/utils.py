import random
from collections import defaultdict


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


import random
from collections import defaultdict
from pathlib import Path

def sample_user_items_as_string(file_path, n_users, n_items):
    """
    Sample n_users random users from a TSV file (user, item, rating)
    and return up to max_items items for each user as a comma-separated string,
    maintaining the order in the file. Also include the count of items per user.

    Args:
        file_path (str or Path): path to the TSV file (no header)
        n_users (int): number of random users to sample
        max_items (int): maximum number of items to return per user (default 100)

    Returns:
        dict: {user_id: {"items": "item1, item2, ...", "count": N}}
    """
    user_items = defaultdict(list)
    
    # Read the file and populate user -> items
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            user, item = parts[0], parts[1]
            user_items[user].append(item)

    # Randomly sample users
    sampled_users = random.sample(list(user_items.keys()), min(n_users, len(user_items)))

    # Convert lists of items to comma-separated strings and add counts
    sampled_data = {}
    for user in sampled_users:
        items_for_user = user_items[user][:n_items]  # take at most max_items
        sampled_data[user] = {
            "items": ", ".join(items_for_user),
            "count": len(items_for_user)
        }

    return sampled_data
