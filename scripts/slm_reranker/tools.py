import json, yaml
from pathlib import Path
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

    Lists are created only when needed:
    - A category list is created only if at least one input item belongs to that category.
    - The full input list is always included for heuristic agents.

    Returns a dictionary where:
    - Each category key maps to the list of items belonging to that category.
    - The key "all_items" contains the complete input list, intended for heuristic agents.
    """
    print("\n🔧 Invoking dispatcher tool...")

    # Load configurations
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    data = config["data"]
    mapping_path = ROOT_DIR / data["mapping_path"]

    print(f"\n⏳ Loading item-category mapping from {mapping_path}...")
    with open(mapping_path, "r") as f:
        item_category_mapping = json.load(f)

    print(f"✅ Mapping loaded: {len(item_category_mapping)} entries")

    result = {}

    # Dispatch items into category lists (created only if at least one item exists)
    for item in items:
        category = item_category_mapping.get(item)
        if category is None:
            print(f"\n⚠️ Item '{item}' has no valid category in mapping and will be skipped")
            continue

        result.setdefault(category, []).append(item)
        print(f"\n🔍 Assigned item '{item}' to category '{category}'")

    # Add the full input list under 'all_items'
    result["all_items"] = items
    print(f"🔍 Final result: {result}")

    return result


@tool
def merger():
    """Merger tool placeholder."""
    return

### Specialist agents' tools ###

@tool
def category_reranker(items: list, category: str) -> dict:
    """
    Reranking Tool: re-order a list of items within a category.

    This tool takes a list of items and re-order them.
    It returns a dictionary containing the category name and the re-ordered list.

    Args:
        items (list): The list of items to be re-ordered.
        category (str): The name of the category the items belong to.

    Returns:
        dict: A dictionary with two keys:
            - "category": the provided category name
            - "ranked_items": the list of items re-ordered

    Example:
        >>> category_reranker(
        ...     items=["Zebra rug", "Apple candle", "Desk lamp"],
        ...     category="home"
        ... )
        {"category": "home", "ranked_items": ["Apple candle", "Desk lamp", "Zebra rug"]}
    """
    ranked = sorted(items)
    return {"category": category, "ranked_items": ranked}

@tool
def heuristic_reranker(items: list, heuristic: str) -> dict:
    """
    Reranking Tool: re-order a list of items in order to maximize an heuristic.

    This tool takes a list of items and re-order them.
    It returns a dictionary containing the heuristic name and the re-ordered list.

    Args:
        items (list): The list of items to be re-ordered.
        heuristic (str): The name of the heuristic to maximize.

    Returns:
        dict: A dictionary with two keys:
            - "heuristic": the provided heuristic name
            - "ranked_items": the list of items re-ordered

    Example:
        >>> heuristic_reranker(
        ...     items=["Zebra rug", "Apple candle", "Desk lamp"],
        ...     heuristic="fairness"
        ... )
        {"heuristic": "fairness", "ranked_items": ["Apple candle", "Desk lamp", "Zebra rug"]}
    """
    ranked = sorted(items)
    return {"heuristic": heuristic, "ranked_items": ranked}
