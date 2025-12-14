import json, yaml, random
from pathlib import Path
from collections import defaultdict, Counter
from langchain.tools import tool

WORKING_DIR = Path(__file__).resolve().parent  # slm_reranker
ROOT_DIR = WORKING_DIR.parent.parent           # SLMRERANKER
CONFIG_PATH = ROOT_DIR / "resources" / "config.yaml"

### Orchestrator tools ###

@tool
def controller():
    """Controller tool placeholder."""
    return

@tool
def dispatcher(items: list[str]) -> dict:
    """
    Dispatch input items to specialist sub-agents.

    This tool prepares agent-specific input lists for a multi-agent reranking system.
    It assigns items to category-based sub-agents according to an item-to-category mapping
    and provides the full input list to heuristic sub-agents.

    Lists are created only when needed.
    - A category list is created only if at least one input item belongs to that category.

    For each category agent:
    - assigns all items belonging to that category;
    - optionally adds n_random random items from the remaining input items.

    For the fairness heuristic agent:
    - assign the most popular items from the input items list.

    Returns a dictionary where:
    - Each category key maps to the list of items belonging to that category.
    - The key "Most_Popular" contains the complete input list, intended for heuristic agents.
    """

    print("\n🔧 Invoking dispatcher tool...")

    # Load configurations
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    n_random = config["n_random"]
    n_most_popular = config["n_most_popular"]

    data = config["data"]
    mapping_path = ROOT_DIR / data["mapping_path"]

    print(f"\n⏳ Loading item-category mapping from {mapping_path}...")
    with open(mapping_path, "r") as f:
        item_category_mapping = json.load(f)

    print(f"✅ Mapping loaded: {len(item_category_mapping)} entries")

    # First pass: group items by category
    category_items = {}
    for item in items:
        category = item_category_mapping.get(item)
        if category is None:
            print(f"\n⚠️ Item '{item}' has no valid category and will be skipped")
            continue
        category_items.setdefault(category, []).append(item)

    result = {}

    # Second pass: add random items per category
    for category, cat_items in category_items.items():
        other_items = [i for i in items if i not in cat_items]

        if n_random > 0 and other_items:
            k = min(n_random, len(other_items))
            random_items = random.sample(other_items, k)
        else:
            random_items = []

        merged_items = cat_items + random_items
        result[category] = merged_items

        print(
            f"\n🔍 Category '{category}': "
            f"{len(cat_items)} category items + {len(random_items)} random items"
        )

    # Popular items list for heuristic agents
    counter = Counter(items)
    popular_items = []
    
    print(f"\n🔍 Most popular items: ")
    for item, count in counter.most_common(n_most_popular):
        popular_items.append(item)
        print(f"item {item} (frequency {count})")

    result["Most_Popular"] = popular_items 

    print(f"\n🔍 Dispatcher output keys: {list(result.keys())}")

    return result


@tool
def merger(lists: list[list[str]], reward_type: str = "inverse") -> list[str]:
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

            if reward_type == "inverse":
                reward = 1 / rank
            else:
                raise ValueError(f"⚠️ Unsupported reward_type: {reward_type}")

            scores[item] += reward

    # Sort items by total score (descending)
    merged_ranking = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    # Return only the ordered item names
    return [item for item, _ in merged_ranking]


### Specialist agents' tools ###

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

    # Load configurations
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    data = config["data"]
    items_metadata_store_path = ROOT_DIR / data["items_metadata_store_path"]

    print(f"\n⏳ Reading items' metadata from {items_metadata_store_path}...")

    # Convert input list to set for faster lookup
    item_ids_set = set(item_ids)
    results_dict = {item_id: {"item_id": item_id, "found": False, "metadata": None} 
                    for item_id in item_ids}

    # Read JSONL line by line
    with open(items_metadata_store_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                parent_asin = item.get("parent_asin")
                if parent_asin in item_ids_set:
                    results_dict[parent_asin] = {
                        "item_id": parent_asin,
                        "found": True,
                        "metadata": item
                    }
            except json.JSONDecodeError:
                continue

    print(f"✅ Metadata retrieval completed.")

    return {"items": list(results_dict.values())}

#TODO: move files loading at file start (una tantum)
#TODO: add error handling