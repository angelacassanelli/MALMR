import json, yaml, random, hashlib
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

DATA_CONFIG = CONFIG.get("data")
if not DATA_CONFIG:
    raise KeyError("❌ Config missing data section")

ITEM_COUNT_MAPPING_PATH = ROOT_DIR / DATA_CONFIG.get("item_count_mapping_path")
ITEM_CATEGORY_MAPPING_PATH = ROOT_DIR / DATA_CONFIG.get("item_category_mapping_path")
METADATA_PATH = ROOT_DIR / DATA_CONFIG.get("items_metadata_path")
PROFILES_PATH = ROOT_DIR / DATA_CONFIG.get("users_profiles_path")

EXPERIMENTAL_SETUP = CONFIG.get("experimental_setup")
SEED = EXPERIMENTAL_SETUP.get("seed", 42) 

n_random_items = EXPERIMENTAL_SETUP.get("n_random_items", 0)
n_most_popular_items = EXPERIMENTAL_SETUP.get("n_most_popular_items", 0)
n_least_popular_items = EXPERIMENTAL_SETUP.get("n_least_popular_items", 0)
n_output_items = EXPERIMENTAL_SETUP.get("n_output_items", None)
merger_reward_type = EXPERIMENTAL_SETUP.get("merger_reward_type", MergerRewardType.POSITION_REWARDED)
agent_weights = EXPERIMENTAL_SETUP.get("agent_weights", None)

## Orchestrator' tools 

@tool
def dispatcher(user_id: str, items: list[str]) -> dict:
    """
    Dispatch input items to specialist sub-agents in a multi-agent reranking system.

    This tool does the following:

    1. Prepares category-specific input lists for category sub-agents using a global
    item-to-category mapping.
    2. For each category agent:
    - Assigns all items from the user's list that belong to the category.
    - Optionally adds up to `n_random_items` additional items randomly sampled from 
        other categories **within the same user's list** for contextual comparison.
    3. Prepares a "Least_Popular" list for heuristic agents:
    - Selects the top-N items based on their global occurrence counts in the 
        dataset (using the global item-count mapping).
    - Items not present in the global mapping are skipped and logged.

    Returns:
        dict: A dictionary with:
            - Each category key mapping to the list of items assigned to that category.
            - "Least_Popular" key mapping to the top-N globally popular items from the user's list.
    """

    print("\n🔧 Invoking dispatcher tool...")

    # Set a deterministic seed per user so their random items 
    # are consistent across runs but differ between users
    user_seed = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 10**8
    random.seed(SEED + user_seed)

    # Load global mappings
    with open(ITEM_COUNT_MAPPING_PATH, "r", encoding="utf-8") as f:
        ITEM_COUNT_MAPPING = json.load(f)
    print(f"✅ Loaded global item-count mapping: {len(ITEM_COUNT_MAPPING)} entries")

    with open(ITEM_CATEGORY_MAPPING_PATH, "r", encoding="utf-8") as f:
        ITEM_CATEGORY_MAPPING = json.load(f)
    print(f"✅ Loaded item-category mapping: {len(ITEM_CATEGORY_MAPPING)} entries")

    # First pass: group items by category
    category_items = {}
    for item in items:
        category = ITEM_CATEGORY_MAPPING.get(item)
        if category is None:
            print(f"\n⚠️ Item '{item}' has no valid category and will be skipped")
            continue
        category_items.setdefault(category, []).append(item)

    result = {}

    # Second pass: add random items per category
    for category, cat_items in category_items.items():
        other_items = [i for i in items if i not in cat_items]

        random_items = random.sample(other_items, min(n_random_items, len(other_items))) if other_items else []
        merged_items = cat_items + random_items
        result[category] = merged_items

        print(f"🔍 Category '{category}': {len(cat_items)} category items + {len(random_items)} random items")

    # Dictionary mapping each input item to its global occurrence count
    # Only includes items present in the global item-count mapping
    input_items_global_counts = {}

    for item in items:
        if item in ITEM_COUNT_MAPPING:
            input_items_global_counts[item] = ITEM_COUNT_MAPPING[item]
        else:
            print(f"⚠️ Item '{item}' skipped: not found in global item-count mapping")

    popular_items = sorted(
        input_items_global_counts.items(), key=lambda x: x[1], reverse=False
    )

    popular_items = [item for item, _ in popular_items[:n_most_popular_items]]

    print(f"🔍 Least popular items (global count):")
    for item in popular_items:
        print(f"    🔸 item {item} (global count: {ITEM_COUNT_MAPPING.get(item, 0)})")

    result["Least_Popular"] = popular_items
    
    return result


# @tool
# def merger(lists: list[list[str]]) -> list[str]:
#     """
#     Merge multiple ranked lists into a single ranked list using position_rewarded rewards.

#     Each item receives a score equal to the sum of its position_rewarded rewards
#     across all lists in which it appears.

#     Position_rewarded reward (default):
#         position 1 -> 1
#         position 2 -> 1/2
#         position 3 -> 1/3
#         ...

#     Args:
#         lists (list[list[str]]): A list of ranked item lists.

#     Returns:
#         list[str]: Final merged list of items sorted by descending score.
#     """
#     print("\n🔧 Invoking merger tool...")

#     scores = defaultdict(float)

#     for ranked_list in lists:
#         for rank, item in enumerate(ranked_list, start=1):
#             if merger_reward_type == MergerRewardType.POSITION_REWARDED:
#                 reward = 1 / rank
#             else:
#                 raise ValueError(f"⚠️ Unsupported reward_type: {merger_reward_type}")
            
#             scores[item] += reward

#     merged_ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)
#     merged_items = [item for item, _ in merged_ranking]

#     return merged_items[:n_output_items] if n_output_items is not None else merged_items


@tool
def merger(partial_lists: dict[str, list[str]]) -> list[str]:
    """
    Merge multiple ranked lists from agents into a single ranked list.

    Supports two reward types: POSITION_REWARDED or AGENT_WEIGHTED.
    Always returns items sorted in descending order (higher score = better rank).
    Uses weight = 1.0 if missing.
    """
    print("\n🔧 Invoking merger tool...")

    scores = defaultdict(float)

    for agent, ranked_list in partial_lists.items():
        # Determine agent weight
        w = 1.0
        if merger_reward_type == MergerRewardType.AGENT_WEIGHTED:
            if agent_weights is not None:
                w = agent_weights.get(agent, 1.0)  # default 1.0 if missing

        # Compute score for each item
        for rank, item in enumerate(ranked_list, start=1):
            if merger_reward_type == MergerRewardType.POSITION_REWARDED:
                scores[item] += 1 / rank
            elif merger_reward_type == MergerRewardType.AGENT_WEIGHTED:
                scores[item] += rank * w
            else:
                raise ValueError(f"⚠️ Unsupported reward_type: {merger_reward_type}")

    # Always descending order: higher score = better
    merged_ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    merged_items = [item for item, _ in merged_ranking]

    return merged_items[:n_output_items] if n_output_items is not None else merged_items


## Specialist agents' tools 

@tool
def retrieve_items_metadata(item_ids: list[str]):
    """
    Retrieve structured metadata for multiple items from a JSONL item store.

    This tool takes a list of item IDs and returns the corresponding metadata
    for each item. If an item ID is not found in the store, the tool indicates
    that the metadata is missing.

    The store is in JSONL format, so the file is read line by line to avoid
    loading the entire file into memory.

    Args:
        item_ids (list[str]): A list of item IDs to retrieve metadata for.

    Returns:
        dict: A dictionary with a single key "items", containing a list of results.
              Each result is a dictionary with the following keys:
                  - "item_id" (str): The ID of the item.
                  - "found" (bool): True if metadata exists for the item, False otherwise.
                  - "metadata" (dict or None): The item's metadata if found, None if not.

    Example:
        >>> retrieve_items_metadata(["B0BQ7PNXSM", "B0ABC12345"])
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
    print("\n🔧 Invoking retrieve_items_metadata tool...")

    results = {item_id: {"item_id": item_id, "found": False, "metadata": None} for item_id in item_ids}
    needed_ids = set(item_ids) 

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                parent_asin = item.get("item_id")
                if parent_asin in needed_ids:
                    results[parent_asin]["found"] = True
                    results[parent_asin]["metadata"] = item
                    needed_ids.remove(parent_asin)
                    if not needed_ids:
                        break
            except json.JSONDecodeError:
                continue

    final_results = list(results.values())
    print(f"✅ Retrieved metadata for {len(item_ids) - len(needed_ids)} items.")
    return {"items": final_results}


@tool
def retrieve_user_profile(user_id: str):
    """
    Retrieve a user profile from the JSONL users_profiles file.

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
