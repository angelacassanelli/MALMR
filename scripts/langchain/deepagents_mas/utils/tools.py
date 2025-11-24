from langchain.tools import tool

from langchain.tools import tool

@tool
def split_items(items: list[str], mapping: dict[str, str]) -> dict:
    """
    Split items into 'home' and 'fashion' categories using the provided mapping.

    Args:
        items: List of item names to categorize.
        mapping: A dict mapping each item to either 'home' or 'fashion'.

    Returns:
        A dict containing two lists:
        {
            "home": [...],
            "fashion": [...]
        }
    """

    result = {
        "home": [],
        "fashion": []
    }

    for item in items:
        category = mapping.get(item)

        if category not in ("home", "fashion"):
            continue

        result[category].append(item)

    return result

@tool
def rerank_items(category: str, items: list[str]) -> dict:
    """
    Rerank a list of items in alphabetical order and return a dict with category and items.

    Args:
        category: The category name ("home" or "fashion").
        items: List of items to be reranked.

    Returns:
        {
            "category": category,
            "items": [sorted items]
        }
    """
    ranked = sorted(items)
    return {
        "category": category,
        "ranked_items": ranked
    }

@tool
def merge_reranked_lists(home_result: dict, fashion_result: dict) -> list[str]:
    """
    Merge two reranked dicts returned by rerank_items.
    'home' items come first, followed by 'fashion' items.

    Args:
        home_result: Dict with {"category": "home", "items": [...]}
        fashion_result: Dict with {"category": "fashion", "items": [...]}

    Returns:
        A single concatenated list of items.
    """
    home_items = home_result.get("items", [])
    fashion_items = fashion_result.get("items", [])
    
    return home_items + fashion_items
