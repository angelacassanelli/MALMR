import json, yaml
import re
from pathlib import Path
from collections import defaultdict
from contextvars import ContextVar
from functools import lru_cache
from langchain.tools import tool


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
HEURISTIC_WRAPPER_NAMES = {f"{heuristic}_agent_wrapper" for heuristic in heuristics}
HEURISTIC_WRAPPER_BY_VARIANT = {
    "diversity": "diversity_agent_wrapper",
    "accuracy": "accuracy_agent_wrapper",
}
MERGER_FORMULA_WEIGHTS_BY_VARIANT = {
    "diversity": {
        "alpha": 0.10,
        "beta": 0.30,
        "gamma": 0.45,
        "delta": 0.15,
    },
    "accuracy": {
        "alpha": 0.15,
        "beta": 0.40,
        "gamma": 0.25,
        "delta": 0.20,
    },
}

DATA_CONFIG = CONFIG.get("data")
if not DATA_CONFIG:
    raise KeyError("❌ Config missing data section")

ITEM_COUNT_MAPPING_PATH = ROOT_DIR / DATA_CONFIG.get("item_count_mapping_path")
ITEM_CATEGORY_MAPPING_PATH = ROOT_DIR / DATA_CONFIG.get("item_category_mapping_path")
METADATA_PATH = ROOT_DIR / DATA_CONFIG.get("item_metadata_path")
PROFILES_PATH = ROOT_DIR / DATA_CONFIG.get("user_profiles_path")
ATTRIBUTE_KEYS_KEEP_PATH = ROOT_DIR / "data" / "processed" / "metadata_attribute_whitelist.tsv"

EXPERIMENTAL_SETUP = CONFIG.get("experimental_setup")

SEED = EXPERIMENTAL_SETUP.get("seed", 42) 
n_output_items = EXPERIMENTAL_SETUP.get("n_output_items", None)

MAX_RECENT_INTERACTIONS_IN_PROFILE = 6
CATEGORY_KEY_ALIASES = {
    "clothing_shoes_and_jewelry": "clothing_shoes_and_jewellery",
}
MISSING_PROFILE = object()
MISSING_ITEM = object()
RAW_ITEM_METADATA_CACHE = {}
CURRENT_LOCAL_TO_ASIN = ContextVar("current_local_to_asin", default={})
CURRENT_ASIN_TO_LOCAL = ContextVar("current_asin_to_local", default={})
CURRENT_USER_ID = ContextVar("current_user_id", default=None)


def set_current_item_id_mapping(local_to_asin: dict[str, str]):
    """Register the per-user local-ID mapping for tool calls and return reset tokens."""
    normalized_local_to_asin = {str(local_id).strip(): str(asin).strip() for local_id, asin in local_to_asin.items()}
    normalized_asin_to_local = {asin: local_id for local_id, asin in normalized_local_to_asin.items()}
    local_to_asin_token = CURRENT_LOCAL_TO_ASIN.set(normalized_local_to_asin)
    asin_to_local_token = CURRENT_ASIN_TO_LOCAL.set(normalized_asin_to_local)
    return local_to_asin_token, asin_to_local_token


def clear_current_item_id_mapping(tokens=None) -> None:
    """Clear or reset the per-user local-ID mapping after a user run completes."""
    if tokens is not None:
        local_to_asin_token, asin_to_local_token = tokens
        CURRENT_LOCAL_TO_ASIN.reset(local_to_asin_token)
        CURRENT_ASIN_TO_LOCAL.reset(asin_to_local_token)
        return

    CURRENT_LOCAL_TO_ASIN.set({})
    CURRENT_ASIN_TO_LOCAL.set({})


def set_current_user_id(user_id: str):
    """Register the current user ID for specialist tool calls."""
    normalized_user_id = str(user_id).strip()
    return CURRENT_USER_ID.set(normalized_user_id)


def clear_current_user_id(token=None) -> None:
    """Clear or reset the current user ID after a user run completes."""
    if token is not None:
        CURRENT_USER_ID.reset(token)
        return

    CURRENT_USER_ID.set(None)


def get_current_user_id() -> str | None:
    """Return the currently bound user ID, if any."""
    return CURRENT_USER_ID.get()


def _to_asin(item_id: str) -> str:
    """Translate a local item ID back to its ASIN when a mapping is active."""
    normalized_item_id = str(item_id).strip()
    return CURRENT_LOCAL_TO_ASIN.get().get(normalized_item_id, normalized_item_id)


def _to_local(item_id: str) -> str:
    """Translate an ASIN to its local item ID when a mapping is active."""
    normalized_item_id = str(item_id).strip()
    return CURRENT_ASIN_TO_LOCAL.get().get(normalized_item_id, normalized_item_id)

## Orchestrator' tools 

@lru_cache(maxsize=1)
def _load_item_count_mapping() -> dict:
    """Load the global item-count mapping once per process."""
    with open(ITEM_COUNT_MAPPING_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _load_item_category_mapping() -> dict:
    """Load the global item-category mapping once per process."""
    with open(ITEM_CATEGORY_MAPPING_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def _load_filtered_user_profile(user_id: str):
    """Load and cache the filtered user profile for repeated specialist calls."""
    with open(PROFILES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                user = json.loads(line.strip())
                if user.get("user_id") == user_id:
                    return _filter_user_profile(user)
            except json.JSONDecodeError:
                continue
    return MISSING_PROFILE

def _normalize_dispatcher_category_key(raw_category: str | None) -> str | None:
    """Map dataset category names to the configured category keys used in prompts/tools."""
    if raw_category is None:
        return None

    normalized = re.sub(r"[^a-z0-9]+", "_", str(raw_category).strip().lower()).strip("_")
    if not normalized:
        return None

    return CATEGORY_KEY_ALIASES.get(normalized, normalized)

@tool
def dispatcher(recommendation_list: list[str]) -> dict:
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
    - Each configured heuristic receives the full recommendation_list (no filtering).
    Returns:
        dict: A dictionary with:
            - Each category key mapping to the list of items assigned to that category.
            - Each heuristic key (e.g., "diversity") mapping to the corresponding heuristic item list.
              For configured heuristics, this is the full recommendation_list.
    """

    print("\n🧠 [ORCHESTRATOR] TOOL_DISPATCHER_START")

    ITEM_CATEGORY_MAPPING = _load_item_category_mapping()
    print(f"🧠 [ORCHESTRATOR] ITEM_CATEGORY_MAPPING_LOADED entries={len(ITEM_CATEGORY_MAPPING)}")

    top_200_items = recommendation_list[:200]
    top_10_items = recommendation_list[:10]
    top_200_asins = [_to_asin(item) for item in top_200_items]

    # First pass: group top-200 items by category
    category_items = {}
    for item, asin_item in zip(top_200_items, top_200_asins):
        raw_category = ITEM_CATEGORY_MAPPING.get(asin_item)
        category = _normalize_dispatcher_category_key(raw_category)
        if category is None:
            print(f"\n⚠️ [ORCHESTRATOR] DISPATCHER_ITEM_SKIPPED item={item} reason=no_valid_category")
            continue
        if category not in categories:
            print(
                f"\n⚠️ [ORCHESTRATOR] DISPATCHER_ITEM_SKIPPED item={item} "
                f"reason=unsupported_category raw_category=\"{raw_category}\" normalized_category=\"{category}\""
            )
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
            f"🧠 [ORCHESTRATOR] DISPATCHER_CATEGORY category={category} "
            f"top10={len(top_10_items)} category_in_top200={len(cat_items)} unique={len(merged_items)}"
        )

    for heuristic in heuristics:
        result[heuristic] = list(recommendation_list)
        print(
            f"🧠 [ORCHESTRATOR] DISPATCHER_HEURISTIC heuristic={heuristic} "
            f"items={len(recommendation_list)}"
        )
    
    return result


def _merge_specialist_lists(
    recommendation_list: list[str],
    partial_lists: dict[str, list[str]],
    *,
    heuristic_wrapper_name: str,
    variant: str,
) -> list[str]:
    """
    Merge category outputs plus one heuristic ranking using the weighted normalized formula.

    C(i) is implemented as the average normalized score across successful category-wrapper
    rankings that contain item i. Missing category or heuristic evidence contributes 0.
    """
    category_score_sums = defaultdict(float)
    category_occurrence_counts = defaultdict(int)
    base_positions = {item: idx for idx, item in enumerate(recommendation_list)}
    weights = MERGER_FORMULA_WEIGHTS_BY_VARIANT[variant]
    base_scores = _build_normalized_rank_scores(recommendation_list)
    heuristic_scores = {}
    heuristic_positions = {}

    for agent, ranked_list in partial_lists.items():
        if agent == heuristic_wrapper_name:
            heuristic_scores = _build_normalized_rank_scores(ranked_list)
            heuristic_positions = {
                item: idx for idx, item in enumerate(ranked_list)
            }
            continue
        if agent in HEURISTIC_WRAPPER_NAMES:
            continue

        category_scores_for_agent = _build_normalized_rank_scores(ranked_list)
        for item, score in category_scores_for_agent.items():
            category_score_sums[item] += score
            category_occurrence_counts[item] += 1

    category_scores = {
        item: total_score / category_occurrence_counts[item]
        for item, total_score in category_score_sums.items()
    }

    merged_ranking = []
    for item in recommendation_list:
        base_score = base_scores.get(item, 0.0)
        category_score = category_scores.get(item, 0.0)
        heuristic_score = heuristic_scores.get(item, 0.0)
        agreement_score = min(category_score, heuristic_score)
        final_score = (
            weights["alpha"] * base_score
            + weights["beta"] * category_score
            + weights["gamma"] * heuristic_score
            + weights["delta"] * agreement_score
        )
        merged_ranking.append((item, final_score))

    if variant == "diversity":
        merged_ranking.sort(
            key=lambda x: (
                -x[1],
                heuristic_positions.get(x[0], float("inf")),
                base_positions.get(x[0], float("inf")),
            )
        )
    else:
        merged_ranking.sort(key=lambda x: (-x[1], base_positions.get(x[0], float("inf"))))
    merged_items = [item for item, _ in merged_ranking]
    merged_items = merged_items[:n_output_items] if n_output_items is not None else merged_items
    return merged_items


def _normalized_rank_score(rank: int, ranking_length: int) -> float:
    """Convert a 1-based rank into a normalized descending score in [0, 1]."""
    if ranking_length <= 1:
        return 1.0
    return 1.0 - ((rank - 1) / (ranking_length - 1))


def _build_normalized_rank_scores(
    ranked_list: list[str],
    *,
    ranking_length: int | None = None,
) -> dict[str, float]:
    """Build item -> normalized score for a ranking, preserving the first occurrence only."""
    if not ranked_list:
        return {}

    effective_length = ranking_length if ranking_length is not None else len(ranked_list)
    scores = {}
    for rank, item in enumerate(ranked_list, start=1):
        if item in scores:
            continue
        scores[item] = _normalized_rank_score(rank, effective_length)
    return scores


def _build_merger_partial_lists(
    category_partial_lists: dict[str, list[str]],
    *,
    heuristic_wrapper_name: str,
    heuristic_ranked_items: list[str] | None,
) -> dict[str, list[str]]:
    """Build the synthetic partial_lists view consumed by the deterministic merge logic."""
    partial_lists = dict(category_partial_lists)
    if heuristic_ranked_items is not None:
        partial_lists[heuristic_wrapper_name] = list(heuristic_ranked_items)
    return partial_lists


@tool
def merger(
    recommendation_list: list[str],
    category_partial_lists: dict[str, list[str]],
    diversity_ranked_items: list[str] | None = None,
    accuracy_ranked_items: list[str] | None = None,
) -> str:
    """
    Merge category outputs once and produce both final rankings.

    Inputs:
    - recommendation_list: original input ranking
    - category_partial_lists: successful category-wrapper outputs only
    - diversity_ranked_items: diversity wrapper ranked_items array, when available
    - accuracy_ranked_items: accuracy wrapper ranked_items array, when available

    Formulas:
    - norm(rank, L) = 1 - (rank - 1) / (L - 1)
    - B(i) = norm(rank of i in recommendation_list, len(recommendation_list))
    - H_v(i) = norm(rank of i in the heuristic list for variant v, len(heuristic list for v))
    - C(i) = average normalized score across successful category-wrapper lists containing i,
      with each category list normalized by its own length
    - A_v(i) = min(C(i), H_v(i))
    - S_acc(i) = 0.15 * B(i) + 0.40 * C(i) + 0.25 * H_acc(i) + 0.20 * A_acc(i)
    - S_div(i) = 0.10 * B(i) + 0.30 * C(i) + 0.45 * H_div(i) + 0.15 * A_div(i)
    - Tie-breaking:
      accuracy -> original recommendation order
      diversity -> diversity heuristic order, then original recommendation order

    Returns:
        JSON object string:
        {
          "diversity_ranked_items": [...],
          "accuracy_ranked_items": [...]
        }
    """
    print("\n🧠 [ORCHESTRATOR] TOOL_MERGER_START")

    diversity_partial_lists = _build_merger_partial_lists(
        category_partial_lists,
        heuristic_wrapper_name=HEURISTIC_WRAPPER_BY_VARIANT["diversity"],
        heuristic_ranked_items=diversity_ranked_items,
    )
    accuracy_partial_lists = _build_merger_partial_lists(
        category_partial_lists,
        heuristic_wrapper_name=HEURISTIC_WRAPPER_BY_VARIANT["accuracy"],
        heuristic_ranked_items=accuracy_ranked_items,
    )

    merged_payload = {
        "diversity_ranked_items": _merge_specialist_lists(
            recommendation_list,
            diversity_partial_lists,
            heuristic_wrapper_name=HEURISTIC_WRAPPER_BY_VARIANT["diversity"],
            variant="diversity",
        ),
        "accuracy_ranked_items": _merge_specialist_lists(
            recommendation_list,
            accuracy_partial_lists,
            heuristic_wrapper_name=HEURISTIC_WRAPPER_BY_VARIANT["accuracy"],
            variant="accuracy",
        ),
    }
    return json.dumps(merged_payload, ensure_ascii=False)


## Specialist agents' tools 

def _filter_user_profile(user: dict) -> dict:
    """Drop profile fields that should not be exposed by the tool."""
    filtered_user = user.copy()

    recent_interactions = filtered_user.get("recent_interactions")
    if isinstance(recent_interactions, list):
        filtered_recent_interactions = []
        for interaction in recent_interactions[:MAX_RECENT_INTERACTIONS_IN_PROFILE]:
            if isinstance(interaction, dict):
                filtered_interaction = interaction.copy()
                filtered_interaction.pop("item_id", None)
                filtered_interaction.pop("timestamp", None)
                filtered_recent_interactions.append(filtered_interaction)
            else:
                filtered_recent_interactions.append(interaction)
        filtered_user["recent_interactions"] = filtered_recent_interactions

    return filtered_user


@tool
def retrieve_user_profile():
    """
    Retrieve a user profile from the JSONL user_profiles file.

    This tool reads the file line by line and returns the profile for the current
    user bound in runtime context.

    Returns:
        dict: {"user_id": ..., "found": True/False, "profile": dict or None}

    Example:
        >>> retrieve_user_profile()
        {
            "user_id": "A1B2C3D4",
            "found": True,
            "profile": { ... full user profile ... }
        }
    """
    current_user_id = get_current_user_id()
    if not current_user_id:
        raise RuntimeError("Current user ID is not bound for retrieve_user_profile")

    print(f"\n🤖 [SPECIALIST] TOOL_RETRIEVE_USER_PROFILE_START user_id={current_user_id}")

    result = {"user_id": current_user_id, "found": False, "profile": None}

    cached_profile = _load_filtered_user_profile(current_user_id)
    if cached_profile is not MISSING_PROFILE:
        result["found"] = True
        result["profile"] = cached_profile

    if result["found"]:
        print(f"🤖 [SPECIALIST] USER_PROFILE_FOUND user_id={current_user_id}")
    else:
        print(f"⚠️ [SPECIALIST] USER_PROFILE_NOT_FOUND user_id={current_user_id}")

    return result


@tool
def retrieve_item_metadata_for_category(item_ids: list[str]):
    """Retrieve item metadata for category agents."""
    return _retrieve_item_metadata(item_ids, view="category")


@tool
def retrieve_item_metadata_for_heuristic(item_ids: list[str]):
    """Retrieve reduced item metadata for heuristic agents."""
    return _retrieve_item_metadata(item_ids, view="heuristic")


def _build_item_metadata_view(item: dict, *, view: str) -> dict | None:
    """Build the metadata payload exposed by the tool for the requested view."""
    raw_metadata = item.get("metadata")
    if not isinstance(raw_metadata, dict):
        return None

    if view == "category":
        payload = raw_metadata.copy()
        payload.pop("store", None)
        payload.pop("price", None)
        payload["attributes"] = _filter_attributes(payload.get("attributes"))
        category = payload.get("category")
        if isinstance(category, dict):
            filtered_category = category.copy()
            filtered_category.pop("path", None)
            payload["category"] = filtered_category
        return payload

    if view == "heuristic":
        payload = {}
        title = raw_metadata.get("title")
        category = raw_metadata.get("category")
        attributes = raw_metadata.get("attributes")

        if title is not None:
            payload["title"] = title

        if isinstance(category, dict):
            heuristic_category = {}
            main_category = category.get("main")
            if main_category is not None:
                heuristic_category["main"] = main_category

            category_path = category.get("path")
            if isinstance(category_path, list) and category_path:
                heuristic_category["path"] = category_path

            if heuristic_category:
                payload["category"] = heuristic_category

        filtered_attributes = _filter_attributes(attributes)
        if isinstance(filtered_attributes, dict):
            payload["attributes"] = filtered_attributes
        elif filtered_attributes is not None:
            payload["attributes"] = filtered_attributes

        return payload

    raise ValueError(f"Unknown metadata view: {view}")


def _filter_attributes(attributes: dict | None) -> dict | None:
    """Keep only whitelisted attribute keys in the tool payload."""
    if not isinstance(attributes, dict):
        return attributes

    filtered_attributes = {}
    for key, value in attributes.items():
        if _normalize_attribute_key(key) in ATTRIBUTE_KEYS_KEEP_NORMALIZED:
            filtered_attributes[key] = value

    return filtered_attributes


def _normalize_attribute_key(key: str) -> str:
    """Normalize attribute keys to match case and singular/plural variants."""
    normalized = re.sub(r"[^a-z0-9]+", " ", str(key).lower()).strip()
    tokens = []
    for token in normalized.split():
        if token.endswith("ies") and len(token) > 3:
            token = token[:-3] + "y"
        elif token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return " ".join(tokens)


def _load_attribute_keys_keep(path: Path) -> set[str]:
    """Load the normalized whitelist of attribute keys to keep."""
    if not path.exists():
        raise FileNotFoundError(f"❌ Attribute keep file not found: {path}")

    keep_keys = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            key = parts[1] if len(parts) == 2 else parts[0]
            normalized_key = _normalize_attribute_key(key)
            if normalized_key:
                keep_keys.add(normalized_key)
    return keep_keys


ATTRIBUTE_KEYS_KEEP_NORMALIZED = _load_attribute_keys_keep(ATTRIBUTE_KEYS_KEEP_PATH)


def _retrieve_item_metadata(item_ids: list[str], *, view: str):
    """
    Retrieve structured metadata for multiple items from a JSONL item store.

    This tool takes a list of item IDs and returns the corresponding metadata
    for each item. If an item ID is not found in the store, the tool indicates
    that the metadata is missing.

    The store is in JSONL format, so the file is read line by line to avoid
    loading the entire file into memory.

    Args:
        item_ids (list[str]): A list of item IDs to retrieve metadata for.
        view (str): Output payload type. Supported values: "category", "heuristic".

    Returns:
        dict: A dictionary with a single key "items", containing a list of results.
              Each result is a dictionary with the following keys:
                  - "item_id" (str): The ID of the item.
                  - "found" (bool): True if metadata exists for the item, False otherwise.
                  - "metadata" (dict or None): Filtered metadata payload for the requested view.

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
    print("\n🤖 [SPECIALIST] TOOL_RETRIEVE_ITEM_METADATA_START")

    results = {item_id: {"item_id": item_id, "found": False, "metadata": None} for item_id in item_ids}
    needed_asins_by_local = {}

    for item_id in item_ids:
        asin_item_id = _to_asin(item_id)
        cached_item = RAW_ITEM_METADATA_CACHE.get(asin_item_id, None)
        if cached_item is MISSING_ITEM:
            continue
        if cached_item is not None:
            results[item_id]["found"] = True
            results[item_id]["metadata"] = _build_item_metadata_view(cached_item, view=view)
            continue
        needed_asins_by_local[item_id] = asin_item_id

    if needed_asins_by_local:
        asin_to_local_ids = defaultdict(list)
        for local_item_id, asin_item_id in needed_asins_by_local.items():
            asin_to_local_ids[asin_item_id].append(local_item_id)
        remaining_asins = set(asin_to_local_ids)

        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    parent_asin = item.get("item_id")
                    if parent_asin in remaining_asins:
                        RAW_ITEM_METADATA_CACHE[parent_asin] = item
                        for local_item_id in asin_to_local_ids[parent_asin]:
                            results[local_item_id]["found"] = True
                            results[local_item_id]["metadata"] = _build_item_metadata_view(item, view=view)
                        remaining_asins.remove(parent_asin)
                        if not remaining_asins:
                            break
                except json.JSONDecodeError:
                    continue

        for missing_asin in remaining_asins:
            RAW_ITEM_METADATA_CACHE[missing_asin] = MISSING_ITEM

    final_results = list(results.values())
    found_items = sum(1 for result in final_results if result["found"])
    print(f"🤖 [SPECIALIST] ITEM_METADATA_RETRIEVED found_items={found_items}")
    return {"items": final_results}
