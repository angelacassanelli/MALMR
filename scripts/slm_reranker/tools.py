from langchain.tools import tool

### Orchestrator tools ###

@tool
def controller():
    """Controller tool placeholder."""
    return

@tool
def dispatcher():
    """Dispatcher tool placeholder."""
    return

@tool
def merger():
    """Merger tool placeholder."""
    return

### Specialist agents' tools ###

@tool
def category_reranker(items: list, category: str) -> dict:
    """
    Reranking Tool: sorts a list of items alphabetically within a category.

    This tool takes a list of items and sorts them in alphabetical order.
    It returns a dictionary containing the category name and the sorted list.

    Args:
        items (list): The list of items to be sorted.
        category (str): The name of the category the items belong to.

    Returns:
        dict: A dictionary with two keys:
            - "category": the provided category name
            - "ranked_items": the list of items sorted alphabetically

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
def heuristic_reranker():
    """Placeholder for heuristic reranker."""
    return
