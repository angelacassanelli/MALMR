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
    code_blocks = re.findall(r"```json\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in code_blocks:
        try:
            data = json.loads(block)
            if isinstance(data, list):
                return [str(x).strip() for x in data][:max_items]
            if isinstance(data, dict):
                for key in ["items", "ranking", "ranked_items", "list"]:
                    if key in data and isinstance(data[key], list):
                        return [str(x).strip() for x in data[key]][:max_items]
        except Exception:
            pass

    # 2) Try to parse the first JSON-like list in text
    list_match = re.search(r"\[[\s\S]*\]", text)
    if list_match:
        list_text = list_match.group(0)
        try:
            data = json.loads(list_text)
            if isinstance(data, list):
                return [str(x).strip() for x in data][:max_items]
        except Exception:
            pass

    # 3) Fallback: extract ASIN-like tokens (10 chars, alnum, uppercase only)
    items = re.findall(r"\\b[A-Z0-9]{10}\\b", text)
    seen = set()
    ordered = []
    for it in items:
        it = it.strip()
        if it not in seen:
            seen.add(it)
            ordered.append(it)
        if len(ordered) >= max_items:
            break
    return ordered


def extract_items_for_sampled_users(recommendations_file, sampled_users_file, n_input_items):
    """
    Extract items for the users listed in a sampled users file (no extra sampling).

    Args:
        recommendations_file (str or Path): Path to recommendations TSV (no header, columns: user_id, item_id, ...).
        sampled_users_file (str or Path): TSV with a 'user_id' column.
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


def extract_tool_calls(message):
    """
    Extract tool call payloads from a message, handling different message shapes.
    Returns a list of tool call dicts (or empty list if none).
    """
    if isinstance(message, dict):
        tool_calls = message.get("tool_calls") or message.get("additional_kwargs", {}).get("tool_calls")
        return tool_calls or []
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        return tool_calls
    return getattr(message, "additional_kwargs", {}).get("tool_calls", []) or []


def validate_ranked_items(expected_items, ranked, expected_len):
    """
    Validate that ranked items are a strict permutation of expected_items.

    Returns:
        (bool, list[str]): (is_valid, reasons)
    """
    # expected_items may be a comma-separated string or a list
    if isinstance(expected_items, str):
        expected_items = [it.strip() for it in expected_items.split(",") if it.strip()]
    reasons = []
    if not ranked:
        reasons.append("no ranked items parsed")
        return False, reasons
    if len(ranked) != expected_len:
        reasons.append(f"ranked list length != {expected_len}")
    if len(set(ranked)) != len(ranked):
        reasons.append("duplicate item IDs in ranked list")
    expected_set = set(expected_items)
    ranked_set = set(ranked)
    if not ranked_set.issubset(expected_set):
        extra = sorted(ranked_set - expected_set)
        reasons.append(f"ranked list contains items not in input list: {extra}")
    return (len(reasons) == 0), reasons
