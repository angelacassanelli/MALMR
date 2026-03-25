import json, yaml
from pathlib import Path
from enum import Enum
from collections import defaultdict
from langchain.tools import tool


class MergerRewardType(str, Enum):
    POSITION_REWARDED = "position_rewarded"
    AGENT_WEIGHTED = "agent_weighted"


WORKING_DIR = Path(__file__).resolve().parent  # SLMRERANKER/scripts/slm_reranker
ROOT_DIR = WORKING_DIR.parent.parent           # SLMRERANKER (root)
CONFIG_PATH = ROOT_DIR / "resources" / "config.yaml"

## Load files
if not CONFIG_PATH.exists():
    raise FileNotFoundError(f"❌ Config file not found: {CONFIG_PATH}")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

categories = CONFIG.get("categories", [])
heuristics = CONFIG.get("heuristics", [])

DATA_CONFIG = CONFIG.get("data")
if not DATA_CONFIG:
    raise KeyError("❌ Config missing data section")

ITEM_COUNT_MAPPING_PATH = ROOT_DIR / DATA_CONFIG.get("item_count_mapping_path")
ITEM_CATEGORY_MAPPING_PATH = ROOT_DIR / DATA_CONFIG.get("item_category_mapping_path")
METADATA_PATH = ROOT_DIR / DATA_CONFIG.get("item_metadata_path")
PROFILES_PATH = ROOT_DIR / DATA_CONFIG.get("user_profiles_path")

EXPERIMENTAL_SETUP = CONFIG.get("experimental_setup")

SEED = EXPERIMENTAL_SETUP.get("seed", 42) 
n_random_items = EXPERIMENTAL_SETUP.get("n_random_items", 0)
n_most_popular_items = EXPERIMENTAL_SETUP.get("n_most_popular_items", 0)
n_least_popular_items = EXPERIMENTAL_SETUP.get("n_least_popular_items", 0)
n_output_items = EXPERIMENTAL_SETUP.get("n_output_items", None)
merger_reward_type = EXPERIMENTAL_SETUP.get("merger_reward_type", MergerRewardType.POSITION_REWARDED)
agent_weights = EXPERIMENTAL_SETUP.get(
    "agent_weights",
    {**{f"{c}_agent_wrapper": 1 for c in categories}, **{f"{h}_agent_wrapper": 1 for h in heuristics}},
)

## Orchestrator' tools 

@tool
def dispatcher(user_id: str, recommendation_list: list[str]) -> dict:
    """
    Dispatch recommendation_list items to specialist sub-agents in a multi-agent reranking system.

    This tool does the following:

    1. Prepares category-specific input lists for category sub-agents using a global
    item-to-category mapping.
    2. For each category agent:
    - Assigns the top-10 items from the input ranking.
    - Adds all items from the same category that appear in the top-200 of the input ranking.
    - Removes duplicates while preserving original ranking order.
    3. Prepares a heuristic-specific list for each heuristic agent:
    - Selects all the items from the user's list.
    - "fairness" receives the full recommendation_list (no filtering).
    Returns:
        dict: A dictionary with:
            - Each category key mapping to the list of items assigned to that category.
            - Each heuristic key (e.g., "fairness") mapping to the corresponding heuristic item list.
              For fairness, this is the full recommendation_list.
    """

    print("\n🔧 Invoking dispatcher tool...")

    # Load global mappings
    with open(ITEM_COUNT_MAPPING_PATH, "r", encoding="utf-8") as f:
        ITEM_COUNT_MAPPING = json.load(f)
    print(f"✅ Loaded global item-count mapping: {len(ITEM_COUNT_MAPPING)} entries")

    with open(ITEM_CATEGORY_MAPPING_PATH, "r", encoding="utf-8") as f:
        ITEM_CATEGORY_MAPPING = json.load(f)
    print(f"✅ Loaded item-category mapping: {len(ITEM_CATEGORY_MAPPING)} entries")

    top_200_items = recommendation_list[:200]
    top_10_items = recommendation_list[:10]

    # First pass: group top-200 items by category
    category_items = {}
    for item in top_200_items:
        category = ITEM_CATEGORY_MAPPING.get(item)
        if category is None:
            print(f"\n⚠️ Item '{item}' has no valid category and will be skipped")
            continue
        category_items.setdefault(category, []).append(item)

    result = {}

    # Second pass: top10 + category items in top200, without duplicates
    for category, cat_items in category_items.items():
        merged_items = []
        seen_items = set()
        for item in top_10_items + cat_items:
            if item in seen_items:
                continue
            seen_items.add(item)
            merged_items.append(item)
        result[category] = merged_items

        print(
            f"🔍 Category '{category}': "
            f"top10={len(top_10_items)} + category_in_top200={len(cat_items)} "
            f"-> unique={len(merged_items)}"
        )

    # Dictionary mapping each input item to its global occurrence count
    # Only includes items present in the global item-count mapping
    input_items_global_counts = {}

    for item in recommendation_list:
        if item in ITEM_COUNT_MAPPING:
            input_items_global_counts[item] = ITEM_COUNT_MAPPING[item]
        else:
            print(f"⚠️ Item '{item}' skipped: not found in global item-count mapping")

    least_popular_items = sorted(
        input_items_global_counts.items(), key=lambda x: x[1], reverse=False
    )

    least_popular_items = [item for item, _ in least_popular_items[:n_least_popular_items]]

    print(f"🔍 Least popular items (global count):")
    for item in least_popular_items:
        print(f"    🔸 item {item} (global count: {ITEM_COUNT_MAPPING.get(item, 0)})")

    # result["fairness"] = least_popular_items
    result["fairness"] = recommendation_list
    
    return result

@tool
def merger(recommendation_list: list[str], partial_lists: dict[str, list[str]]) -> list[str]:
    """
    Merge multiple ranked lists from agents into a single ranked list.

    Supports POSITION_REWARDED.
    Always returns items sorted in descending order (higher score = better rank).

    POSITION_REWARDED scoring:
    - add score 1/rank from the original recommendation_list
    - add score 1/rank from the fairness list, if present
    - add the average category contribution, computed as:
      (sum of 1/rank across category lists where the item appears) / number of category lists where it appears

    Formula for an item i:

      final_score(i) =
          score_rec(i)
        + score_fairness(i)
        + avg_category_score(i)

    where:
      score_rec(i) = 1 / rank of i in recommendation_list
      score_fairness(i) = 1 / rank of i in partial_lists["fairness"], or 0 if absent
      avg_category_score(i) =
          (sum over category lists c containing i of 1 / rank_c(i))
          / (number of category lists containing i)

    Category lists are all entries in partial_lists except "fairness".
    Ties are broken using the original recommendation_list order:
    if two items have the same final score, the item appearing earlier in
    recommendation_list is ranked higher.
    """
    print("\n🔧 Invoking merger tool...")

    if merger_reward_type != MergerRewardType.POSITION_REWARDED:
        raise ValueError(f"⚠️ Unsupported reward_type: {merger_reward_type}")

    scores = defaultdict(float)
    category_score_sums = defaultdict(float)
    category_occurrence_counts = defaultdict(int)
    base_positions = {item: idx for idx, item in enumerate(recommendation_list)}

    # Seed scores with recommendation_list positions (1-based).
    for rank, item in enumerate(recommendation_list, start=1):
        scores[item] += 1 / rank

    for agent, ranked_list in partial_lists.items():
        for rank, item in enumerate(ranked_list, start=1):
            if agent == "fairness":
                scores[item] += 1 / rank
            else:
                category_score_sums[item] += 1 / rank
                category_occurrence_counts[item] += 1

    for item, total_category_score in category_score_sums.items():
        scores[item] += total_category_score / category_occurrence_counts[item]

    # Always descending order: higher score = better
    merged_ranking = sorted(
        scores.items(),
        key=lambda x: (-x[1], base_positions.get(x[0], float("inf")))
    )
    merged_items = [item for item, _ in merged_ranking]

    return merged_items[:n_output_items] if n_output_items is not None else merged_items


## Specialist agents' tools 

@tool
def retrieve_user_profile(user_id: str):
    """
    Retrieve a user profile from the JSONL user_profiles file.

    This tool reads the file line by line and returns the profile for the given user_id.
    If the user_id is not found, returns found=False and metadata=None.

    Args:
        user_id (str): The ID of the user to retrieve.

    Returns:
        dict: {"user_id": ..., "found": True/False, "profile": dict or None}

    Example:
        >>> retrieve_user_profile("A1B2C3D4")
        {
            "user_id": "A1B2C3D4",
            "found": True,
            "profile": { ... full user profile ... }
        }
    """
    print(f"\n🔧 Invoking retrieve_user_profile for user_id: {user_id}...")

    result = {"user_id": user_id, "found": False, "profile": None}

    with open(PROFILES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                user = json.loads(line.strip())
                if user.get("user_id") == user_id:
                    result["found"] = True
                    result["profile"] = user
                    break 
            except json.JSONDecodeError:
                continue

    if result["found"]:
        print(f"✅ User profile found for user_id: {user_id}")
    else:
        print(f"⚠️ User profile NOT found for user_id: {user_id}")

    return result


@tool
def retrieve_item_metadata_for_category(item_ids: list[str]):
    """Retrieve item metadata for category agents (drops rating_number; average_rating not included)."""
    return _retrieve_item_metadata(item_ids, drop_count=True)


@tool
def retrieve_item_metadata_for_heuristic(item_ids: list[str]):
    """Retrieve item metadata for heuristic agents (average_rating not included)."""
    return _retrieve_item_metadata(item_ids)


def _retrieve_item_metadata(item_ids: list[str], *, drop_count: bool=False):
    """
    Retrieve structured metadata for multiple items from a JSONL item store.

    This tool takes a list of item IDs and returns the corresponding metadata
    for each item. If an item ID is not found in the store, the tool indicates
    that the metadata is missing.

    The store is in JSONL format, so the file is read line by line to avoid
    loading the entire file into memory.

    Rating fields:
    - average_rating is not present in the metadata file.
    - rating_number can be removed (drop_count=True).

    Args:
        item_ids (list[str]): A list of item IDs to retrieve metadata for.

    Returns:
        dict: A dictionary with a single key "items", containing a list of results.
              Each result is a dictionary with the following keys:
                  - "item_id" (str): The ID of the item.
                  - "found" (bool): True if metadata exists for the item, False otherwise.
                  - "metadata" (dict or None): The item's metadata if found, None if not.

    Example:
        >>> retrieve_item_metadata(["B0BQ7PNXSM", "B0ABC12345"])
        {
            "items": [
                {
                    "item_id": "B0BQ7PNXSM",
                    "found": True,
                    "metadata": { ... full metadata ... }
                },
                {
                    "item_id": "B0ABC12345",
                    "found": False,
                    "metadata": None
                }
            ]
        }
    """
    print("\n🔧 Invoking retrieve_item_metadata tool...")

    results = {item_id: {"item_id": item_id, "found": False, "metadata": None} for item_id in item_ids}
    needed_ids = set(item_ids) 

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                parent_asin = item.get("item_id")
                if parent_asin in needed_ids:
                    results[parent_asin]["found"] = True
                    # Remove rating fields from quality if present
                    quality = item.get("quality")
                    if isinstance(quality, dict):
                        if drop_count:
                            quality.pop("rating_number", None)
                    results[parent_asin]["metadata"] = item
                    needed_ids.remove(parent_asin)
                    if not needed_ids:
                        break
            except json.JSONDecodeError:
                continue

    final_results = list(results.values())
    print(f"✅ Retrieved metadata for {len(item_ids) - len(needed_ids)} items.")
    return {"items": final_results}
