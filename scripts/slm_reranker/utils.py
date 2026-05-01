import pandas as pd
from collections import defaultdict
from collections import Counter
import json
import re

JSON_DECODER = json.JSONDecoder()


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


def build_local_item_id_maps(item_ids: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Create stable per-user local IDs for an ordered list of item IDs."""
    width = max(3, len(str(len(item_ids))))
    asin_to_local = {}
    local_to_asin = {}

    for idx, item_id in enumerate(item_ids, start=1):
        normalized_item_id = str(item_id).strip()
        if normalized_item_id in asin_to_local:
            raise ValueError(f"Duplicate item ID in recommendation list: {normalized_item_id}")

        local_id = f"ID{idx:0{width}d}"
        asin_to_local[normalized_item_id] = local_id
        local_to_asin[local_id] = normalized_item_id

    return asin_to_local, local_to_asin


def map_item_ids(item_ids: list[str], item_id_map: dict[str, str]) -> list[str]:
    """Map a list of item IDs using the provided dictionary, preserving order."""
    return [item_id_map.get(str(item_id).strip(), str(item_id).strip()) for item_id in item_ids]


def _extract_ranked_items_from_data(data, max_items: int, truncate_to_max_items: bool = True):
    """Extract ranked items from a parsed JSON value."""
    if isinstance(data, list):
        items = [str(x).strip() for x in data]
        return items[:max_items] if truncate_to_max_items else items

    if isinstance(data, dict):
        value = data.get("ranked_items")
        if isinstance(value, list):
            items = [str(x).strip() for x in value]
            return items[:max_items] if truncate_to_max_items else items

    return None


def _iter_json_values(text: str):
    """Yield JSON values found in free-form text without greedy bracket matching."""
    idx = 0
    text_len = len(text)

    while idx < text_len:
        if text[idx] not in "[{":
            idx += 1
            continue

        try:
            data, end = JSON_DECODER.raw_decode(text[idx:])
        except json.JSONDecodeError:
            idx += 1
            continue

        yield data
        idx += max(end, 1)


def _extract_ranked_items_from_json_text(text: str, max_items: int, truncate_to_max_items: bool = True):
    """Extract ranked items from the last valid JSON content embedded in text."""
    if not text:
        return None

    last_extracted = None

    code_blocks = re.findall(r"```json\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in code_blocks:
        try:
            data = json.loads(block)
        except Exception:
            continue
        extracted = _extract_ranked_items_from_data(
            data,
            max_items,
            truncate_to_max_items=truncate_to_max_items,
        )
        if extracted is not None:
            last_extracted = extracted

    for data in _iter_json_values(text):
        extracted = _extract_ranked_items_from_data(
            data,
            max_items,
            truncate_to_max_items=truncate_to_max_items,
        )
        if extracted is not None:
            last_extracted = extracted

    return last_extracted


def extract_ranked_items_from_text(
    text: str,
    max_items: int,
    allowed_items: list[str] | None = None,
    allow_id_fallback: bool = False,
    truncate_to_max_items: bool = True,
):
    """
    Extract ranked item_ids from a free-form LLM response.

    By default, only valid JSON objects/lists are accepted. Optional token fallback
    is available for legacy callers that explicitly opt in.
    """
    if not text:
        return []

    extracted = _extract_ranked_items_from_json_text(
        text,
        max_items,
        truncate_to_max_items=truncate_to_max_items,
    )
    if extracted is not None:
        return extracted

    if not allow_id_fallback:
        return []

    if allowed_items:
        allowed_items_set = {str(item).strip() for item in allowed_items if str(item).strip()}
        items = []
        for token in re.findall(r"\b[A-Za-z0-9_]+\b", text):
            if token in allowed_items_set:
                items.append(token)
    else:
        items = re.findall(r"\b[A-Z0-9]{10}\b", text)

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


def extract_partial_lists_from_text(text: str):
    """
    Extract partial_lists from a free-form LLM response.
    Supports either:
    - {"partial_lists": {...}}
    - a raw dict whose values are ranked item lists

    Returns None unless the extracted structure is exactly:
    dict[str, list[str]]
    """
    if not text:
        return None

    def _normalize_partial_lists(data):
        if not isinstance(data, dict) or not data:
            return None

        normalized = {}
        for key, value in data.items():
            if not isinstance(key, str):
                return None
            if not isinstance(value, list):
                return None

            normalized_items = []
            for item in value:
                if not isinstance(item, str):
                    return None
                item = item.strip()
                if not item:
                    return None
                normalized_items.append(item)

            normalized[key] = normalized_items

        return normalized

    code_blocks = re.findall(r"```json\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = code_blocks + [text]

    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue

        for data in _iter_json_values(candidate):
            if isinstance(data, dict) and "partial_lists" in data:
                normalized = _normalize_partial_lists(data["partial_lists"])
                if normalized is not None:
                    return normalized

            normalized = _normalize_partial_lists(data)
            if normalized is not None:
                return normalized

    return None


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
    print(f"🧠 [ORCHESTRATOR] SAMPLED_USERS_LOADED count={len(sampled_users_set)} file={sampled_users_file}")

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
        print(f"⚠️ [ORCHESTRATOR] RECOMMENDATION_LINES_SKIPPED count={skipped} file={recommendations_file}")

    sampled_data = {}
    for user in sampled_users:
        items = user_items.get(user, [])
        total_items = len(items)

        if total_items == 0:
            print(f"⚠️ [ORCHESTRATOR] USER_RECOMMENDATIONS_MISSING user={user}")
            sampled_data[user] = ""
            continue

        if total_items < n_input_items:
            print(f"⚠️ [ORCHESTRATOR] USER_RECOMMENDATIONS_SHORT user={user} requested={n_input_items} available={total_items}")
            items_for_user = items
        else:
            items_for_user = items[:n_input_items]

        print(f"🧠 [ORCHESTRATOR] USER_INPUT_ITEMS user={user} count={len(items_for_user)}")
        sampled_data[user] = ", ".join(items_for_user)

    return sampled_data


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


def classify_ranked_items_policy_errors(
    expected_items,
    ranked,
    expected_len,
    *,
    allow_missing: bool = False,
    allow_empty: bool = False,
) -> list[str]:
    """Return validation labels under a configurable ranked-list policy."""
    if isinstance(expected_items, str):
        expected_items = [it.strip() for it in expected_items.split(",") if it.strip()]

    labels = []
    normalized_ranked = [str(item).strip() for item in ranked if str(item).strip()] if ranked else []
    expected_set = set(expected_items)
    ranked_set = set(normalized_ranked)

    if not normalized_ranked:
        if not allow_empty:
            labels.append("no_ranked_items")
        return labels

    if len(normalized_ranked) > expected_len:
        labels.append("too_many_items")

    if len(ranked_set) != len(normalized_ranked):
        labels.append("duplicate_item")

    if ranked_set - expected_set:
        labels.append("new_item")

    if not allow_missing and expected_set - ranked_set:
        labels.append("missing_item")

    return labels


def summarize_ranked_items_policy_counts(
    expected_items,
    ranked,
    expected_len,
    *,
    allow_missing: bool = False,
    allow_empty: bool = False,
) -> dict[str, int]:
    """Return quantitative ranked-list validation counts under a configurable policy."""
    if isinstance(expected_items, str):
        expected_items = [it.strip() for it in expected_items.split(",") if it.strip()]

    normalized_ranked = [str(item).strip() for item in ranked if str(item).strip()] if ranked else []
    expected_set = set(expected_items)
    ranked_set = set(normalized_ranked)
    ranked_counter = Counter(normalized_ranked)
    counts: dict[str, int] = {}

    if not normalized_ranked:
        if not allow_empty:
            counts["no_ranked_items"] = 1
        return counts

    too_many_items = max(len(normalized_ranked) - expected_len, 0)
    if too_many_items > 0:
        counts["too_many_items"] = too_many_items

    duplicate_items = sum(item_count - 1 for item_count in ranked_counter.values() if item_count > 1)
    if duplicate_items > 0:
        counts["duplicate_item"] = duplicate_items

    new_items = sum(item_count for item, item_count in ranked_counter.items() if item not in expected_set)
    if new_items > 0:
        counts["new_item"] = new_items

    if not allow_missing:
        missing_items = len(expected_set - ranked_set)
        if missing_items > 0:
            counts["missing_item"] = missing_items

    return counts


def validate_ranked_items_allow_missing(
    expected_items,
    ranked,
    expected_len,
    *,
    allow_empty: bool = False,
):
    """
    Validate that ranked items contain no new/duplicate IDs and do not exceed expected_len.

    Missing items are allowed.
    """
    labels = classify_ranked_items_policy_errors(
        expected_items,
        ranked,
        expected_len,
        allow_missing=True,
        allow_empty=allow_empty,
    )

    reasons = []
    if "no_ranked_items" in labels:
        reasons.append("no ranked items parsed")
    if "too_many_items" in labels:
        reasons.append(f"ranked list length > {expected_len}")
    if "duplicate_item" in labels:
        reasons.append("duplicate item IDs in ranked list")
    if "new_item" in labels:
        if isinstance(expected_items, str):
            expected_items = [it.strip() for it in expected_items.split(",") if it.strip()]
        expected_set = set(expected_items)
        normalized_ranked = [str(item).strip() for item in ranked if str(item).strip()] if ranked else []
        extra = sorted(set(normalized_ranked) - expected_set)
        reasons.append(f"ranked list contains items not in input list: {extra}")

    return (len(labels) == 0), reasons


def classify_ranked_items_validation_errors(expected_items, ranked, expected_len) -> list[str]:
    """Return stable labels for common ranked-list validation failures."""
    if isinstance(expected_items, str):
        expected_items = [it.strip() for it in expected_items.split(",") if it.strip()]

    labels = []
    normalized_ranked = [str(item).strip() for item in ranked if str(item).strip()] if ranked else []
    expected_set = set(expected_items)
    ranked_set = set(normalized_ranked)

    if not normalized_ranked:
        labels.append("no_ranked_items")
        return labels

    if len(ranked_set) != len(normalized_ranked):
        labels.append("duplicate_item")

    if ranked_set - expected_set:
        labels.append("new_item")

    if expected_set - ranked_set:
        labels.append("missing_item")

    return labels


def summarize_ranked_items_validation_counts(expected_items, ranked, expected_len) -> dict[str, int]:
    """Return quantitative counts for strict ranked-list validation failures."""
    counts = summarize_ranked_items_policy_counts(
        expected_items,
        ranked,
        expected_len,
        allow_missing=False,
        allow_empty=False,
    )
    counts.pop("too_many_items", None)
    return counts
