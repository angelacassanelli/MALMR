import json, yaml, random
from pathlib import Path
from collections import defaultdict, Counter
from langchain.tools import tool

WORKING_DIR = Path(__file__).resolve().parent  # slm_reranker
ROOT_DIR = WORKING_DIR.parent.parent           # SLMRERANKER
CONFIG_PATH = ROOT_DIR / "resources" / "config.yaml"

# Load files

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

DATA_CONFIG = CONFIG["data"]
N_RANDOM = CONFIG.get("n_random", 1)
N_MOST_POPULAR = CONFIG.get("n_most_popular", 1)
TOP_N = CONFIG.get("top_n", None)

# Item-count mapping
ITEM_COUNT_MAPPING_PATH = ROOT_DIR /  DATA_CONFIG["item_count_mapping_path"]
with open(ITEM_COUNT_MAPPING_PATH, "r", encoding="utf-8") as f:
    ITEM_COUNT_MAPPING = json.load(f)
print(f"✅ Loaded global item-count mapping: {len(ITEM_COUNT_MAPPING)} entries")

# Item-category mapping
ITEM_CATEGORY_MAPPING_PATH = ROOT_DIR / DATA_CONFIG["item_category_mapping_path"]
with open(ITEM_CATEGORY_MAPPING_PATH, "r", encoding="utf-8") as f:
    ITEM_CATEGORY_MAPPING = json.load(f)
print(f"✅ Loaded item-category mapping: {len(ITEM_CATEGORY_MAPPING)} entries")

# Item-metadata 
METADATA_STORE_PATH = ROOT_DIR / DATA_CONFIG["items_metadata_store_path"]
ITEM_METADATA = {}
with open(METADATA_STORE_PATH, "r", encoding="utf-8") as f:
    for line in f:
        try:
            item = json.loads(line.strip())
            parent_asin = item.get("parent_asin")
            if parent_asin:
                ITEM_METADATA[parent_asin] = item
        except json.JSONDecodeError:
            continue
print(f"✅ Loaded items metadata: {len(ITEM_METADATA)} entries")


# --- Orchestrator tools --- #

@tool
def controller():
    """Controller tool placeholder."""
    return


@tool
def dispatcher(items: list[str]) -> dict:
    """
    Dispatch input items to specialist sub-agents in a multi-agent reranking system.

    This tool does the following:

    1. Prepares category-specific input lists for category sub-agents using a global
    item-to-category mapping.
    2. For each category agent:
    - Assigns all items that belong to the category.
    - Optionally adds up to `n_random` additional items randomly sampled from 
        the remaining items to provide contextual comparison.
    3. Prepares a "Most_Popular" list for heuristic agents:
    - Selects the top-N items based on their global occurrence counts in the 
        dataset (using the global item-count mapping).
    - Items not present in the global mapping are skipped and logged.

    Returns:
        dict: A dictionary with:
            - Each category key mapping to the list of items assigned to that category.
            - "Most_Popular" key mapping to the top-N globally popular items from 
            the input list.
    """

    print("\n🔧 Invoking dispatcher tool...")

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

        random_items = random.sample(other_items, min(N_RANDOM, len(other_items))) if other_items else []
        merged_items = cat_items + random_items
        result[category] = merged_items

        print(f"\n🔍 Category '{category}': {len(cat_items)} category items + {len(random_items)} random items")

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

    popular_items = [item for item, _ in popular_items[:N_MOST_POPULAR]]

    print(f"\n🔍 Most popular items (global count):")
    for item in popular_items:
        print(f"    🔸 item {item} (global count: {ITEM_COUNT_MAPPING.get(item, 0)})")

    result["Most_Popular"] = popular_items
    
    print(f"\n🔍 Dispatcher output keys: {list(result.keys())}")

    return result


@tool
def merger(lists: list[list[str]], reward_type: str = "positional") -> list[str]:
    """
    Merge multiple ranked lists into a single ranked list using positional rewards.

    Each item receives a score equal to the sum of its positional rewards
    across all lists in which it appears.

    Positional reward (default):
        position 1 -> 1
        position 2 -> 1/2
        position 3 -> 1/3
        ...

    Args:
        lists (list[list[str]]): A list of ranked item lists.
        reward_type (str): Type of positional reward. Currently supported:
            - "inverse": reward = 1 / position

    Returns:
        list[str]: Final merged list of items sorted by descending score.
    """
    print("\n🔧 Invoking merger tool...")

    scores = defaultdict(float)

    for ranked_list in lists:
        for rank, item in enumerate(ranked_list, start=1):
            # if reward_type == "positional":
            #     reward = 1 / rank
            # else:
            #     raise ValueError(f"⚠️ Unsupported reward_type: {reward_type}")
            reward = 1 / rank
            scores[item] += reward

    merged_ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    merged_items = [item for item, _ in merged_ranking]

    return merged_items[:TOP_N] if TOP_N is not None else merged_items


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

    results = []
    for item_id in item_ids:
        if item_id in ITEM_METADATA:
            print(f"    🔸 item {item_id} found.")
            results.append({"item_id": item_id, "found": True, "metadata": ITEM_METADATA[item_id]})
        else:
            print(f"    🔸 item {item_id} not found.")
            results.append({"item_id": item_id, "found": False, "metadata": None})

    print(f"✅ Metadata retrieval completed for {len(item_ids)} items.")
    return {"items": results}
