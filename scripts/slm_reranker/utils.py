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


def sample_user_items_as_string(file_path, n_users, n_input_items):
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
