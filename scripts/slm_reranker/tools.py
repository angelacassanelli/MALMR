import json, yaml
import math
import re
from pathlib import Path
from collections import Counter, defaultdict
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
CATEGORY_WRAPPER_NAMES = {f"{category}_agent_wrapper" for category in categories}
HEURISTIC_WRAPPER_NAMES = {f"{heuristic}_agent_wrapper" for heuristic in heuristics}
HEURISTIC_WRAPPER_BY_VARIANT = {
    "diversity": "diversity_agent_wrapper",
    "accuracy": "accuracy_agent_wrapper",
}
MERGER_CATEGORY_HOME_SHARE = 0.80
CATEGORY_CROSS_SIGNAL_MAX_SHARE = 0.70
CATEGORY_TOP10_CROSS_SIGNAL_PENALTY = 0.25
ACCURACY_BASE_SHARE = 0.40
ACCURACY_HEURISTIC_SHARE = 0.20
ACCURACY_HEURISTIC_CATEGORY_AGREEMENT_SHARE = 0.30
ACCURACY_CATEGORY_SHARE = 0.10
ACCURACY_CATEGORY_HOME_ONLY_SHARE = 0.95
ACCURACY_CATEGORY_CROSS_SHARE = 0.05
ACCURACY_CATEGORY_FALLBACK_CROSS_SHARE = 0.20
DIVERSITY_RELEVANCE_BASE_SHARE = 0.10
DIVERSITY_RELEVANCE_HEURISTIC_SHARE = 0.55
DIVERSITY_RELEVANCE_CATEGORY_SHARE = 0.20
DIVERSITY_RELEVANCE_HEURISTIC_CATEGORY_AGREEMENT_SHARE = 0.15
DIVERSITY_GAIN_DISTANCE_SHARE = 0.70
DIVERSITY_GAIN_COVERAGE_SHARE = 0.30
HIERARCHY_LEVELS = (1, 2, 3)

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

MAX_RECENT_INTERACTIONS_IN_PROFILE = 10
MAX_PREFERENCE_TRAITS_IN_PROFILE = 40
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
    if variant == "accuracy":
        return _merge_accuracy_list(
            recommendation_list,
            partial_lists,
            heuristic_wrapper_name=heuristic_wrapper_name,
        )
    if variant == "diversity":
        return _merge_diversity_list(
            recommendation_list,
            partial_lists,
            heuristic_wrapper_name=heuristic_wrapper_name,
        )
    raise ValueError(f"Unsupported merger variant: {variant}")


def _discounted_rank_score(rank: int) -> float:
    """Return a top-heavy DCG-style rank score."""
    if rank <= 0:
        return 1.0
    return 1.0 / math.log2(rank + 1)


def _build_discounted_rank_scores(
    ranked_list: list[str],
) -> dict[str, float]:
    """Build item -> discounted score for a ranking, preserving first occurrence only."""
    if not ranked_list:
        return {}

    scores = {}
    for rank, item in enumerate(ranked_list, start=1):
        if item in scores:
            continue
        scores[item] = _discounted_rank_score(rank)
    return scores


def _wrapper_name_to_dispatcher_key(wrapper_name: str) -> str | None:
    """Convert `<key>_agent_wrapper` back into the dispatcher/category key."""
    if not isinstance(wrapper_name, str):
        return None
    suffix = "_agent_wrapper"
    if not wrapper_name.endswith(suffix):
        return None
    key = wrapper_name[: -len(suffix)].strip()
    return key or None


def _normalize_category_partial_lists_for_merger(
    category_partial_lists: dict[str, list[str]],
) -> dict[str, list[str]]:
    """
    Canonicalize merger category-partial-list keys to wrapper names.

    The live orchestrator often passes dispatcher keys such as `electronics`, while
    the merger logic expects canonical wrapper names such as
    `electronics_agent_wrapper` to recover the item's own-category signal.
    """
    normalized_partial_lists = {}
    source_quality_by_wrapper = {}

    for raw_key, ranked_list in category_partial_lists.items():
        normalized_key = str(raw_key).strip()
        if not normalized_key:
            continue

        if normalized_key in CATEGORY_WRAPPER_NAMES:
            canonical_wrapper_name = normalized_key
            source_quality = 1
        else:
            dispatcher_key = _normalize_dispatcher_category_key(normalized_key)
            candidate_wrapper_name = f"{dispatcher_key}_agent_wrapper" if dispatcher_key else None
            if candidate_wrapper_name in CATEGORY_WRAPPER_NAMES:
                canonical_wrapper_name = candidate_wrapper_name
            else:
                canonical_wrapper_name = normalized_key
            source_quality = 0

        existing_quality = source_quality_by_wrapper.get(canonical_wrapper_name, -1)
        if source_quality >= existing_quality:
            normalized_partial_lists[canonical_wrapper_name] = list(ranked_list)
            source_quality_by_wrapper[canonical_wrapper_name] = source_quality

    return normalized_partial_lists


def _load_raw_items_for_asins(asin_ids: set[str]) -> None:
    """Populate the raw item metadata cache for the requested ASIN ids."""
    pending_asins = {
        str(asin_id).strip()
        for asin_id in asin_ids
        if str(asin_id).strip() and RAW_ITEM_METADATA_CACHE.get(str(asin_id).strip()) is None
    }
    if not pending_asins:
        return

    with open(METADATA_PATH, "r", encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line.strip())
            except json.JSONDecodeError:
                continue

            asin_id = item.get("item_id")
            if asin_id not in pending_asins:
                continue

            RAW_ITEM_METADATA_CACHE[asin_id] = item
            pending_asins.remove(asin_id)
            if not pending_asins:
                break

    for asin_id in pending_asins:
        RAW_ITEM_METADATA_CACHE[asin_id] = MISSING_ITEM


def _get_item_home_categories(item_ids: list[str]) -> dict[str, str | None]:
    """Map each item to its normalized main category, when available."""
    item_category_mapping = _load_item_category_mapping()
    home_categories = {}
    for item_id in item_ids:
        asin_id = _to_asin(item_id)
        raw_category = item_category_mapping.get(asin_id)
        home_categories[item_id] = _normalize_dispatcher_category_key(raw_category)
    return home_categories


def _extract_category_path(item: dict) -> tuple[str, ...] | None:
    """Extract the hierarchical category path from one raw metadata record."""
    metadata = item.get("metadata")
    if not isinstance(metadata, dict):
        return None

    category = metadata.get("category")
    if not isinstance(category, dict):
        return None

    path = category.get("path")
    if not isinstance(path, list):
        return None

    normalized_path = tuple(str(part).strip() for part in path if str(part).strip())
    return normalized_path or None


def _get_item_category_paths(item_ids: list[str]) -> dict[str, tuple[str, ...] | None]:
    """Load hierarchical category paths for the requested items."""
    asin_ids = {_to_asin(item_id) for item_id in item_ids if str(item_id).strip()}
    _load_raw_items_for_asins(asin_ids)

    paths_by_item = {}
    for item_id in item_ids:
        asin_id = _to_asin(item_id)
        raw_item = RAW_ITEM_METADATA_CACHE.get(asin_id)
        if raw_item is None or raw_item is MISSING_ITEM:
            paths_by_item[item_id] = None
            continue
        paths_by_item[item_id] = _extract_category_path(raw_item)
    return paths_by_item


def _mean_or_zero(values: list[float]) -> float:
    """Return the arithmetic mean or 0 for empty lists."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def _cross_category_signal(
    cross_scores: list[float],
    *,
    is_top10_item: bool,
) -> float:
    """Build a cautious cross-category signal and downweight top-10 broadcast effects."""
    if not cross_scores:
        return 0.0

    cross_avg = _mean_or_zero(cross_scores)
    cross_max = max(cross_scores)
    cross_signal = (
        CATEGORY_CROSS_SIGNAL_MAX_SHARE * cross_max
        + (1.0 - CATEGORY_CROSS_SIGNAL_MAX_SHARE) * cross_avg
    )
    if is_top10_item:
        cross_signal *= CATEGORY_TOP10_CROSS_SIGNAL_PENALTY
    return cross_signal


def _path_prefix(path: tuple[str, ...] | None, level: int) -> tuple[str, ...] | None:
    """Return the category path prefix up to the requested hierarchy level."""
    if not path:
        return None
    cutoff = min(level, len(path))
    return path[:cutoff]


def _longest_common_prefix_len(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    """Return the common prefix length between two category paths."""
    prefix_len = 0
    for left_part, right_part in zip(left, right):
        if left_part != right_part:
            break
        prefix_len += 1
    return prefix_len


def _hierarchical_category_distance(
    left: tuple[str, ...] | None,
    right: tuple[str, ...] | None,
) -> float | None:
    """Return the normalized hierarchical distance between two category paths."""
    if not left or not right:
        return None
    max_depth = max(len(left), len(right))
    if max_depth == 0:
        return None
    common_depth = _longest_common_prefix_len(left, right)
    return 1.0 - (common_depth / max_depth)


def _build_category_signal_by_item(
    recommendation_list: list[str],
    category_partial_lists: dict[str, list[str]],
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    """
    Build category relevance signals for each candidate item.

    The item's own category wrapper is the primary signal. Cross-category exposure
    contributes only a small amount through the average score, which helps keep the
    merger faithful to category-specific relevance instead of blindly averaging all
    six category rankings.
    """
    category_partial_lists = _normalize_category_partial_lists_for_merger(category_partial_lists)
    category_scores_by_wrapper = {
        wrapper_name: _build_discounted_rank_scores(ranked_list)
        for wrapper_name, ranked_list in category_partial_lists.items()
    }
    home_categories = _get_item_home_categories(recommendation_list)
    top10_items = set(recommendation_list[:10])

    signal_by_item = {}
    own_category_score_by_item = {}
    category_support_count_by_item = {}

    for item_id in recommendation_list:
        home_category = home_categories.get(item_id)
        home_wrapper_name = f"{home_category}_agent_wrapper" if home_category else None
        own_category_score = 0.0
        if home_wrapper_name is not None:
            own_category_score = category_scores_by_wrapper.get(home_wrapper_name, {}).get(item_id, 0.0)

        support_scores = [
            scores[item_id]
            for scores in category_scores_by_wrapper.values()
            if item_id in scores
        ]
        cross_scores = [
            scores[item_id]
            for wrapper_name, scores in category_scores_by_wrapper.items()
            if wrapper_name != home_wrapper_name and item_id in scores
        ]
        category_support_count_by_item[item_id] = len(support_scores)
        cross_signal = _cross_category_signal(
            cross_scores,
            is_top10_item=item_id in top10_items,
        )

        if own_category_score > 0.0 and cross_signal > 0.0:
            category_signal = (
                MERGER_CATEGORY_HOME_SHARE * own_category_score
                + (1.0 - MERGER_CATEGORY_HOME_SHARE) * cross_signal
            )
        elif own_category_score > 0.0:
            category_signal = own_category_score
        else:
            category_signal = cross_signal

        signal_by_item[item_id] = category_signal
        own_category_score_by_item[item_id] = own_category_score

    return signal_by_item, own_category_score_by_item, category_support_count_by_item


def _merge_accuracy_list(
    recommendation_list: list[str],
    partial_lists: dict[str, list[str]],
    *,
    heuristic_wrapper_name: str,
) -> list[str]:
    """Build the accuracy-focused ranking from the base order plus specialist support."""
    base_positions = {item: idx for idx, item in enumerate(recommendation_list)}
    base_scores = _build_discounted_rank_scores(recommendation_list)
    heuristic_ranked_list = partial_lists.get(heuristic_wrapper_name, [])
    heuristic_scores = _build_discounted_rank_scores(heuristic_ranked_list)
    heuristic_positions = {item: idx for idx, item in enumerate(heuristic_ranked_list)}
    top10_items = set(recommendation_list[:10])

    category_partial_lists = {
        wrapper_name: ranked_list
        for wrapper_name, ranked_list in partial_lists.items()
        if wrapper_name not in HEURISTIC_WRAPPER_NAMES
    }
    _, own_category_score_by_item, _ = _build_category_signal_by_item(
        recommendation_list,
        category_partial_lists,
    )

    category_scores_by_wrapper = {
        wrapper_name: _build_discounted_rank_scores(ranked_list)
        for wrapper_name, ranked_list in _normalize_category_partial_lists_for_merger(category_partial_lists).items()
    }
    home_categories = _get_item_home_categories(recommendation_list)

    category_signal_by_item = {}
    for item_id in recommendation_list:
        home_category = home_categories.get(item_id)
        home_wrapper_name = f"{home_category}_agent_wrapper" if home_category else None
        own_category_score = 0.0
        if home_wrapper_name is not None:
            own_category_score = category_scores_by_wrapper.get(home_wrapper_name, {}).get(item_id, 0.0)

        cross_scores = [
            scores[item_id]
            for wrapper_name, scores in category_scores_by_wrapper.items()
            if wrapper_name != home_wrapper_name and item_id in scores
        ]
        cross_signal = _cross_category_signal(
            cross_scores,
            is_top10_item=item_id in top10_items,
        )

        if own_category_score > 0.0 and cross_signal > 0.0:
            category_signal = (
                ACCURACY_CATEGORY_HOME_ONLY_SHARE * own_category_score
                + ACCURACY_CATEGORY_CROSS_SHARE * cross_signal
            )
        elif own_category_score > 0.0:
            category_signal = own_category_score
        else:
            category_signal = ACCURACY_CATEGORY_FALLBACK_CROSS_SHARE * cross_signal

        category_signal_by_item[item_id] = category_signal

    merged_ranking = []
    for item_id in recommendation_list:
        base_score = base_scores.get(item_id, 0.0)
        heuristic_score = heuristic_scores.get(item_id, base_score)
        category_score = category_signal_by_item.get(item_id, 0.0)
        heuristic_category_agreement_score = math.sqrt(max(heuristic_score * category_score, 0.0))
        final_score = (
            ACCURACY_HEURISTIC_SHARE * heuristic_score
            + ACCURACY_HEURISTIC_CATEGORY_AGREEMENT_SHARE * heuristic_category_agreement_score
            + ACCURACY_CATEGORY_SHARE * category_score
            + ACCURACY_BASE_SHARE * base_score
        )
        merged_ranking.append((item_id, final_score))

    merged_ranking.sort(
        key=lambda entry: (
            -entry[1],
            base_positions.get(entry[0], float("inf")),
            heuristic_positions.get(entry[0], float("inf")),
            -own_category_score_by_item.get(entry[0], 0.0),
        )
    )
    merged_items = [item_id for item_id, _ in merged_ranking]
    return merged_items[:n_output_items] if n_output_items is not None else merged_items


def _diversity_lambda(position: int) -> float:
    """Use conservative diversity pressure to protect accuracy on the diversity list."""
    if position <= 25:
        return 0.24
    if position <= 50:
        return 0.17
    return 0.10


def _diversity_candidate_pool_size(position: int) -> int:
    """Restrict diversification to the most relevant remaining items at each position."""
    if position <= 25:
        return 18
    if position <= 50:
        return 24
    return 36


def _compute_diversity_gain(
    *,
    item_path: tuple[str, ...] | None,
    selected_items: list[str],
    category_paths_by_item: dict[str, tuple[str, ...] | None],
    prefix_counts_by_level: dict[int, Counter],
    global_prefix_totals_by_level: dict[int, Counter],
) -> float:
    """
    Estimate the list-wise diversity gain of adding one candidate item.

    When the selection prefix is still empty, pairwise distance is undefined, so the
    gain falls back to metadata-backed global rarity of the item's category prefixes.
    """
    if not item_path:
        return 0.0

    distance_values = []
    for selected_item_id in selected_items:
        distance = _hierarchical_category_distance(item_path, category_paths_by_item.get(selected_item_id))
        if distance is not None:
            distance_values.append(distance)
    avg_distance = _mean_or_zero(distance_values)

    coverage_values = []
    for level in HIERARCHY_LEVELS:
        prefix = _path_prefix(item_path, level)
        if prefix is None:
            continue
        if selected_items:
            coverage_values.append(1.0 / math.sqrt(1.0 + prefix_counts_by_level[level][prefix]))
            continue

        global_count = global_prefix_totals_by_level[level][prefix]
        if global_count > 0:
            coverage_values.append(1.0 / math.sqrt(global_count))
    coverage_bonus = _mean_or_zero(coverage_values)

    return (
        DIVERSITY_GAIN_DISTANCE_SHARE * avg_distance
        + DIVERSITY_GAIN_COVERAGE_SHARE * coverage_bonus
    )


def _merge_diversity_list(
    recommendation_list: list[str],
    partial_lists: dict[str, list[str]],
    *,
    heuristic_wrapper_name: str,
) -> list[str]:
    """Build the diversity-focused ranking with greedy list-wise selection."""
    base_positions = {item: idx for idx, item in enumerate(recommendation_list)}
    base_scores = _build_discounted_rank_scores(recommendation_list)
    heuristic_ranked_list = partial_lists.get(heuristic_wrapper_name, [])
    heuristic_scores = _build_discounted_rank_scores(heuristic_ranked_list)
    heuristic_positions = {item: idx for idx, item in enumerate(heuristic_ranked_list)}

    category_partial_lists = {
        wrapper_name: ranked_list
        for wrapper_name, ranked_list in partial_lists.items()
        if wrapper_name not in HEURISTIC_WRAPPER_NAMES
    }
    category_signal_by_item, own_category_score_by_item, category_support_count_by_item = _build_category_signal_by_item(
        recommendation_list,
        category_partial_lists,
    )
    category_paths_by_item = _get_item_category_paths(recommendation_list)
    global_prefix_totals_by_level = {level: Counter() for level in HIERARCHY_LEVELS}
    for item_path in category_paths_by_item.values():
        for level in HIERARCHY_LEVELS:
            prefix = _path_prefix(item_path, level)
            if prefix is not None:
                global_prefix_totals_by_level[level][prefix] += 1

    remaining_items = list(recommendation_list)
    selected_items: list[str] = []
    prefix_counts_by_level = {level: Counter() for level in HIERARCHY_LEVELS}

    while remaining_items:
        next_position = len(selected_items) + 1
        diversity_lambda = _diversity_lambda(next_position)
        candidate_pool_size = _diversity_candidate_pool_size(next_position)
        best_item = None
        best_key = None

        relevance_sorted_items = sorted(
            remaining_items,
            key=lambda item_id: (
                -(
                    DIVERSITY_RELEVANCE_HEURISTIC_SHARE * heuristic_scores.get(item_id, base_scores.get(item_id, 0.0))
                    + DIVERSITY_RELEVANCE_CATEGORY_SHARE * category_signal_by_item.get(item_id, 0.0)
                    + DIVERSITY_RELEVANCE_HEURISTIC_CATEGORY_AGREEMENT_SHARE
                    * math.sqrt(
                        max(
                            heuristic_scores.get(item_id, base_scores.get(item_id, 0.0))
                            * category_signal_by_item.get(item_id, 0.0),
                            0.0,
                        )
                    )
                    + DIVERSITY_RELEVANCE_BASE_SHARE * base_scores.get(item_id, 0.0)
                ),
                heuristic_positions.get(item_id, float("inf")),
                -own_category_score_by_item.get(item_id, 0.0),
                base_positions.get(item_id, float("inf")),
            ),
        )
        candidate_items = relevance_sorted_items[:candidate_pool_size]

        for item_id in candidate_items:
            heuristic_score = heuristic_scores.get(item_id, base_scores.get(item_id, 0.0))
            category_score = category_signal_by_item.get(item_id, 0.0)
            heuristic_category_agreement_score = math.sqrt(max(heuristic_score * category_score, 0.0))
            relevance_score = (
                DIVERSITY_RELEVANCE_HEURISTIC_SHARE * heuristic_score
                + DIVERSITY_RELEVANCE_CATEGORY_SHARE * category_score
                + DIVERSITY_RELEVANCE_HEURISTIC_CATEGORY_AGREEMENT_SHARE * heuristic_category_agreement_score
                + DIVERSITY_RELEVANCE_BASE_SHARE * base_scores.get(item_id, 0.0)
            )
            diversity_gain = _compute_diversity_gain(
                item_path=category_paths_by_item.get(item_id),
                selected_items=selected_items,
                category_paths_by_item=category_paths_by_item,
                prefix_counts_by_level=prefix_counts_by_level,
                global_prefix_totals_by_level=global_prefix_totals_by_level,
            )
            final_score = (
                (1.0 - diversity_lambda) * relevance_score
                + diversity_lambda * diversity_gain
            )

            candidate_key = (
                final_score,
                relevance_score,
                heuristic_score,
                category_support_count_by_item.get(item_id, 0),
                own_category_score_by_item.get(item_id, 0.0),
                -base_positions.get(item_id, float("inf")),
            )
            if best_key is None or candidate_key > best_key:
                best_item = item_id
                best_key = candidate_key

        if best_item is None:
            break

        selected_items.append(best_item)
        remaining_items.remove(best_item)
        item_path = category_paths_by_item.get(best_item)
        for level in HIERARCHY_LEVELS:
            prefix = _path_prefix(item_path, level)
            if prefix is not None:
                prefix_counts_by_level[level][prefix] += 1

    return selected_items[:n_output_items] if n_output_items is not None else selected_items


def _build_merger_partial_lists(
    category_partial_lists: dict[str, list[str]],
    *,
    heuristic_wrapper_name: str,
    heuristic_ranked_items: list[str] | None,
) -> dict[str, list[str]]:
    """Build the synthetic partial_lists view consumed by the deterministic merge logic."""
    partial_lists = _normalize_category_partial_lists_for_merger(category_partial_lists)
    if heuristic_ranked_items is not None:
        partial_lists[heuristic_wrapper_name] = list(heuristic_ranked_items)
    return partial_lists


def build_accuracy_ranking_from_specialists(
    recommendation_list: list[str],
    category_partial_lists: dict[str, list[str]],
    accuracy_ranked_items: list[str] | None = None,
) -> list[str]:
    """Public helper used by offline evaluators to reproduce the live accuracy merger."""
    accuracy_partial_lists = _build_merger_partial_lists(
        category_partial_lists,
        heuristic_wrapper_name=HEURISTIC_WRAPPER_BY_VARIANT["accuracy"],
        heuristic_ranked_items=accuracy_ranked_items,
    )
    return _merge_accuracy_list(
        recommendation_list,
        accuracy_partial_lists,
        heuristic_wrapper_name=HEURISTIC_WRAPPER_BY_VARIANT["accuracy"],
    )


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
      accepts either dispatcher keys (e.g. `electronics`) or canonical wrapper
      keys (e.g. `electronics_agent_wrapper`)
    - diversity_ranked_items: diversity wrapper ranked_items array, when available
    - accuracy_ranked_items: accuracy wrapper ranked_items array, when available

    Formulas:
    - rank_score(rank) = 1 / log2(rank + 1)
    - H_v(i) = discounted score from the heuristic ranking for variant v
    - C_own(i) = discounted score from the item's own category wrapper, when available
    - C_cross(i) = cautious cross-category signal from non-home wrappers only,
      using 0.70 * max + 0.30 * average and downweighting top-10 broadcast effects
    - C(i) = 0.80 * C_own(i) + 0.20 * C_cross(i) when both exist, otherwise
      C_own(i) or C_cross(i)
    - Accuracy merger:
      B(i) = discounted score from the input ranking
      H_acc(i) = discounted score from the accuracy ranking, falling back to B(i) when missing
      C_acc(i) = 0.90 * C_own(i) + 0.10 * C_cross(i) when both exist, otherwise
      C_own(i) or 0.60 * C_cross(i)
      S_acc(i) = 0.60 * H_acc(i) + 0.25 * sqrt(H_acc(i) * C_acc(i))
                 + 0.10 * C_acc(i) + 0.05 * B(i)
    - Diversity merger:
      Rel_div(i) = 0.55 * H_div(i) + 0.20 * C(i) + 0.15 * sqrt(H_div(i) * C(i))
                   + 0.10 * B(i)
      Gain_div(i | S) = 0.70 * avg_hierarchical_distance(i, S) + 0.30 * hierarchical_prefix_novelty(i, S)
      when S is empty, the prefix-novelty term uses global rarity of category prefixes
      across the candidate set to make the first pick diversity-aware
      candidate_set_t = top-m remaining items by Rel_div(i), with m=18 for positions 1-25,
      m=24 for positions 26-50, and m=36 afterwards
      S_div(i | S, t) = (1 - lambda_t) * Rel_div(i) + lambda_t * Gain_div(i | S)
      where lambda_t = 0.24 for positions 1-25, 0.17 for 26-50, and 0.10 afterwards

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
    filtered_user["preference_traits"] = _filter_preference_traits(user)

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


def _filter_preference_traits(user: dict) -> dict | None:
    """Cap exposed preference traits while preserving category structure."""
    raw_preference_traits = user.get("preference_traits")
    if not isinstance(raw_preference_traits, dict):
        return raw_preference_traits

    normalized_traits = {}
    total_traits = 0
    for category_name, traits in raw_preference_traits.items():
        if not isinstance(traits, list):
            continue
        cleaned_traits = [str(trait).strip() for trait in traits if str(trait).strip()]
        normalized_traits[category_name] = cleaned_traits
        total_traits += len(cleaned_traits)

    if total_traits <= MAX_PREFERENCE_TRAITS_IN_PROFILE:
        return normalized_traits

    long_term_categories = user.get("long_term_preferences", {}).get("categories", {})

    def _trait_category_priority(category_name: str) -> tuple[float, float, str]:
        category_preferences = long_term_categories.get(category_name, {})
        if not isinstance(category_preferences, dict):
            return (0.0, 0.0, category_name)
        return (
            float(category_preferences.get("num_ratings", 0)),
            float(category_preferences.get("avg_rating", 0.0)),
            category_name,
        )

    ordered_categories = sorted(
        normalized_traits,
        key=_trait_category_priority,
        reverse=True,
    )
    trimmed_traits = {category_name: [] for category_name in normalized_traits}
    next_trait_index = {category_name: 0 for category_name in normalized_traits}
    kept_traits = 0

    while kept_traits < MAX_PREFERENCE_TRAITS_IN_PROFILE:
        added_trait = False
        for category_name in ordered_categories:
            category_traits = normalized_traits[category_name]
            trait_index = next_trait_index[category_name]
            if trait_index >= len(category_traits):
                continue

            trimmed_traits[category_name].append(category_traits[trait_index])
            next_trait_index[category_name] += 1
            kept_traits += 1
            added_trait = True

            if kept_traits >= MAX_PREFERENCE_TRAITS_IN_PROFILE:
                break

        if not added_trait:
            break

    return trimmed_traits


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
