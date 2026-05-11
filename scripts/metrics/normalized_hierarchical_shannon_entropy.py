"""
Compute normalized hierarchical Shannon entropy for one method and one users-file cohort.

Compared sources:
  - one explicit MALMR accuracy file
  - one explicit MALMR diversity file
  - the four baseline files (MMR, Random, RxQuAD, xQuAD)

Metric:
  - for each item, use its category path from metadata
  - at hierarchy level L, represent an item by the path prefix up to depth L
  - if the path is shorter than L, use its deepest available prefix
  - for each user top-k list, compute Shannon entropy over those level-L labels
  - normalize by the maximum possible entropy given:
      min(number of usable items in the list, number of catalog labels at level L)
  - average the normalized entropy over users

Output:
  - one TSV under `data/metrics/normalized_hierarchical_shannon_entropy/`
  - one row for each of:
      MALMR_accuracy, MALMR_diversity, MMR, Random, RxQuAD, xQuAD
  - one column per `(level, k)` pair:
      `normalized_entropy_l1_at_25`, ...

Default levels:
  - level 1
  - level 2
  - level 3

Default cutoffs:
  - 25
  - 50
  - 100

Run:
  python3 scripts/metrics/normalized_hierarchical_shannon_entropy.py \
    --method itemknn \
    --users-file test_users_50 \
    --malmr-accuracy data/reranked/MALMR_itemknn_test_users_50_prompts_v2_hyb_llm-qwen3-5-35b-a3b-out4096_slm-qwen2-5-14b-out768_accuracy.tsv \
    --malmr-diversity data/reranked/MALMR_itemknn_test_users_50_prompts_v2_hyb_llm-qwen3-5-35b-a3b-out4096_slm-qwen2-5-14b-out768_diversity.tsv \
    --levels 1 2 3 \
    --topk 25 50 100
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

DATA_PROCESSED = Path("data/processed")
DATA_RECOMMENDATIONS = Path("data/recommendations")
DATA_BASELINES = Path("data/reranking_baselines")
DATA_BASELINES_RERANKED = DATA_BASELINES / "reranked"
DATA_METRICS = Path("data/metrics/normalized_hierarchical_shannon_entropy")

ITEM_CATEGORY_MAPPING = DATA_PROCESSED / "item_category_mapping.json"
ITEM_METADATA = DATA_PROCESSED / "item_metadata.jsonl"

DEFAULT_TOPKS = [25, 50, 100]
DEFAULT_LEVELS = [1, 2, 3]
MAX_EVAL_ITEMS = 100
METHODS = ["itemknn", "userknn"]

BASELINE_CANDIDATES_BY_METHOD = {
    "itemknn": {
        "MMR": [
            DATA_RECOMMENDATIONS / "ItemKNN_200_MMR_100.tsv",
            DATA_BASELINES_RERANKED / "ItemKNN_200_MMR_100.tsv",
            DATA_BASELINES / "ItemKNN_MMR.tsv",
            DATA_BASELINES / "ItemKNN_200_MMR.tsv",
            DATA_BASELINES / "ItemKNN_MMR_200.tsv",
        ],
        "Random": [
            DATA_RECOMMENDATIONS / "ItemKNN_200_Random_100.tsv",
            DATA_BASELINES_RERANKED / "ItemKNN_200_Random_100.tsv",
            DATA_BASELINES / "ItemKNN_Random.tsv",
            DATA_BASELINES / "ItemKNN_200_Random.tsv",
            DATA_BASELINES / "ItemKNN_Random_200.tsv",
        ],
        "RxQuAD": [
            DATA_RECOMMENDATIONS / "ItemKNN_200_RxQuAD_100.tsv",
            DATA_BASELINES_RERANKED / "ItemKNN_200_RxQuAD_100.tsv",
            DATA_BASELINES / "ItemKNN_RxQuAD.tsv",
            DATA_BASELINES / "ItemKNN_200_RxQuAD.tsv",
            DATA_BASELINES / "ItemKNN_RxQuAD_200.tsv",
        ],
        "xQuAD": [
            DATA_RECOMMENDATIONS / "ItemKNN_200_xQuAD_100.tsv",
            DATA_BASELINES_RERANKED / "ItemKNN_200_xQuAD_100.tsv",
            DATA_BASELINES / "ItemKNN_xQuAD.tsv",
            DATA_BASELINES / "ItemKNN_200_xQuAD.tsv",
            DATA_BASELINES / "ItemKNN_xQuAD_200.tsv",
        ],
    },
    "userknn": {
        "MMR": [
            DATA_RECOMMENDATIONS / "UserKNN_200_MMR_100.tsv",
            DATA_BASELINES_RERANKED / "UserKNN_200_MMR_100.tsv",
            DATA_BASELINES / "UserKNN_MMR.tsv",
            DATA_BASELINES / "UserKNN_200_MMR.tsv",
            DATA_BASELINES / "UserKNN_MMR_200.tsv",
        ],
        "Random": [
            DATA_RECOMMENDATIONS / "UserKNN_200_Random_100.tsv",
            DATA_BASELINES_RERANKED / "UserKNN_200_Random_100.tsv",
            DATA_BASELINES / "UserKNN_Random.tsv",
            DATA_BASELINES / "UserKNN_200_Random.tsv",
            DATA_BASELINES / "UserKNN_Random_200.tsv",
        ],
        "RxQuAD": [
            DATA_RECOMMENDATIONS / "UserKNN_200_RxQuAD_100.tsv",
            DATA_BASELINES_RERANKED / "UserKNN_200_RxQuAD_100.tsv",
            DATA_BASELINES / "UserKNN_RxQuAD.tsv",
            DATA_BASELINES / "UserKNN_200_RxQuAD.tsv",
            DATA_BASELINES / "UserKNN_RxQuAD_200.tsv",
        ],
        "xQuAD": [
            DATA_RECOMMENDATIONS / "UserKNN_200_xQuAD_100.tsv",
            DATA_BASELINES_RERANKED / "UserKNN_200_xQuAD_100.tsv",
            DATA_BASELINES / "UserKNN_xQuAD.tsv",
            DATA_BASELINES / "UserKNN_200_xQuAD.tsv",
            DATA_BASELINES / "UserKNN_xQuAD_200.tsv",
        ],
    },
}

ADDITIONAL_RECOMMENDER_PATHS = {
    "ItemKNN_200": DATA_RECOMMENDATIONS / "ItemKNN_200.tsv",
    "UserKNN_200": DATA_RECOMMENDATIONS / "UserKNN_200.tsv",
}


def mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def shannon_entropy(labels: Sequence[Tuple[str, ...]]) -> float | None:
    if not labels:
        return None
    counts = Counter(labels)
    total = len(labels)
    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy


def normalize_users_file_stem(value: str) -> str:
    candidate = value.strip()
    if candidate.endswith(".tsv"):
        return Path(candidate).stem
    return Path(candidate).name


def resolve_users_file_path(value: str) -> Path:
    raw = Path(value)
    candidates = [raw]
    if raw.suffix != ".tsv":
        candidates.append(Path(f"{value}.tsv"))
    candidates.append(DATA_PROCESSED / raw.name)
    if raw.suffix != ".tsv":
        candidates.append(DATA_PROCESSED / f"{raw.name}.tsv")
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing users file: {value}")


def first_existing(paths: Sequence[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def resolve_existing_path(value: str) -> Path:
    path = Path(value)
    if path.exists():
        return path
    raise FileNotFoundError(f"Missing file: {value}")


def infer_output_stem(accuracy_path: Path, diversity_path: Path) -> str:
    accuracy_stem = accuracy_path.stem
    diversity_stem = diversity_path.stem
    if accuracy_stem.endswith("_accuracy") and diversity_stem.endswith("_diversity"):
        accuracy_prefix = accuracy_stem[: -len("_accuracy")]
        diversity_prefix = diversity_stem[: -len("_diversity")]
        if accuracy_prefix == diversity_prefix:
            return accuracy_prefix
    return diversity_stem


def load_users(path: Path) -> set[str]:
    users = set()
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header and "user_id" in header:
            user_idx = header.index("user_id")
        else:
            user_idx = 0
            if header:
                users.add(header[user_idx])
        for row in reader:
            if row:
                users.add(row[user_idx])
    return users


def load_rankings(path: Path, users_filter: set[str]) -> Dict[str, List[Tuple[str, float]]]:
    rankings: Dict[str, List[Tuple[str, float]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        has_header = header and "user_id" in header
        if has_header:
            user_idx = header.index("user_id")
            item_idx = header.index("item_id") if "item_id" in header else 1
            score_idx = header.index("rank") if "rank" in header else (2 if len(header) > 2 else None)
        else:
            user_idx = 0
            item_idx = 1
            score_idx = 2 if header and len(header) > 2 else None
            if header:
                user = header[user_idx]
                if user in users_filter:
                    item = header[item_idx] if len(header) > item_idx else ""
                    score = float(header[score_idx]) if score_idx is not None and len(header) > score_idx else 0.0
                    rankings.setdefault(user, []).append((item, score))

        for row in reader:
            if not row:
                continue
            user = row[user_idx]
            if user not in users_filter:
                continue
            item = row[item_idx] if len(row) > item_idx else ""
            score = float(row[score_idx]) if score_idx is not None and len(row) > score_idx else 0.0
            rankings.setdefault(user, []).append((item, score))
    return rankings


def order_rankings(rankings: Dict[str, List[Tuple[str, float]]]) -> Dict[str, List[str]]:
    ordered: Dict[str, List[str]] = {}
    for user, items in rankings.items():
        items_sorted = sorted(items, key=lambda entry: entry[1], reverse=True)
        ordered[user] = [item for item, _ in items_sorted]
    return ordered


def filter_rankings_to_users(rankings: Dict[str, List[str]], users: set[str]) -> Dict[str, List[str]]:
    return {user: rankings[user] for user in users if user in rankings}


def truncate_rankings(
    rankings: Dict[str, Sequence[str]],
    *,
    limit: int = MAX_EVAL_ITEMS,
) -> Dict[str, List[str]]:
    return {user: list(items[:limit]) for user, items in rankings.items()}


def load_top_categories(path: Path) -> Dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing item_category_mapping: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def collect_unique_items(*rankings: Dict[str, Sequence[str]]) -> set[str]:
    unique_items: set[str] = set()
    for ranking in rankings:
        for items in ranking.values():
            unique_items.update(items)
    return unique_items


def load_hierarchical_paths(path: Path, target_items: Iterable[str]) -> Dict[str, List[str]]:
    if not path.exists():
        return {}
    remaining = set(target_items)
    if not remaining:
        return {}

    resolved: Dict[str, List[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not remaining:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = row.get("item_id")
            if item_id not in remaining:
                continue
            category = row.get("metadata", {}).get("category", {})
            path_values = category.get("path")
            if isinstance(path_values, list):
                cleaned = [str(part).strip() for part in path_values if str(part).strip()]
                if cleaned:
                    resolved[item_id] = cleaned
            remaining.discard(item_id)
    return resolved


def build_hierarchical_paths(
    items: Iterable[str],
    *,
    top_categories_by_item: Dict[str, str],
    hierarchical_paths_by_item: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    resolved_paths: Dict[str, List[str]] = {}
    for item in items:
        if item in hierarchical_paths_by_item:
            resolved_paths[item] = hierarchical_paths_by_item[item]
        elif item in top_categories_by_item:
            resolved_paths[item] = [top_categories_by_item[item]]
    return resolved_paths


def load_catalog_hierarchical_paths(
    *,
    top_categories_by_item: Dict[str, str],
    hierarchical_paths_by_item: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    all_items = set(top_categories_by_item) | set(hierarchical_paths_by_item)
    return build_hierarchical_paths(
        all_items,
        top_categories_by_item=top_categories_by_item,
        hierarchical_paths_by_item=hierarchical_paths_by_item,
    )


def prefix_label(path: Sequence[str], level: int) -> Tuple[str, ...]:
    depth = min(level, len(path))
    return tuple(path[:depth])


def count_catalog_labels_by_level(
    hierarchical_paths_by_item: Dict[str, Sequence[str]],
    levels: Sequence[int],
) -> Dict[int, int]:
    label_sets_by_level: Dict[int, set[Tuple[str, ...]]] = {level: set() for level in levels}
    for path in hierarchical_paths_by_item.values():
        for level in levels:
            label_sets_by_level[level].add(prefix_label(path, level))
    return {level: len(label_sets_by_level[level]) for level in levels}


def normalized_shannon_entropy(
    labels: Sequence[Tuple[str, ...]],
    *,
    catalog_label_count: int,
) -> float | None:
    entropy = shannon_entropy(labels)
    if entropy is None:
        return None
    max_distinct_labels = min(len(labels), catalog_label_count)
    if max_distinct_labels <= 1:
        return 0.0
    return entropy / math.log2(max_distinct_labels)


def compute_avg_normalized_hierarchical_entropy(
    rankings_by_user: Dict[str, Sequence[str]],
    *,
    top_k: int,
    level: int,
    catalog_label_count: int,
    hierarchical_paths_by_item: Dict[str, Sequence[str]],
) -> float | None:
    per_user_entropy: list[float] = []
    for items in rankings_by_user.values():
        labels = [
            prefix_label(hierarchical_paths_by_item[item], level)
            for item in items[:top_k]
            if item in hierarchical_paths_by_item
        ]
        entropy = normalized_shannon_entropy(labels, catalog_label_count=catalog_label_count)
        if entropy is not None:
            per_user_entropy.append(entropy)
    return mean_or_none(per_user_entropy)


def format_float(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "NA"


def write_summary(
    path: Path,
    *,
    topks: Sequence[int],
    levels: Sequence[int],
    rows: List[Tuple[str, Dict[Tuple[int, int], str]]],
) -> None:
    columns = [f"normalized_entropy_l{level}_at_{top_k}" for top_k in topks for level in levels]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["file", *columns])
        for label, values in rows:
            writer.writerow([label, *[values[(top_k, level)] for top_k in topks for level in levels]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute normalized hierarchical Shannon entropy.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--users-file", required=True, help="Users cohort stem/path (e.g. test_users_50).")
    parser.add_argument("--malmr-accuracy", required=True, help="Path to the MALMR accuracy TSV.")
    parser.add_argument("--malmr-diversity", required=True, help="Path to the MALMR diversity TSV.")
    parser.add_argument("--levels", nargs="+", type=int, default=DEFAULT_LEVELS, help="Hierarchy levels to evaluate.")
    parser.add_argument("--topk", nargs="+", type=int, default=DEFAULT_TOPKS, help="Top-k cutoffs to evaluate.")
    args = parser.parse_args()

    method = args.method
    users_file_path = resolve_users_file_path(args.users_file)
    malmr_accuracy_path = resolve_existing_path(args.malmr_accuracy)
    malmr_diversity_path = resolve_existing_path(args.malmr_diversity)
    levels = sorted({level for level in args.levels if level > 0})
    topks = sorted({top_k for top_k in args.topk if 0 < top_k <= MAX_EVAL_ITEMS})
    if not levels:
        raise ValueError("At least one positive hierarchy level is required.")
    if not topks:
        raise ValueError(f"At least one positive top-k value up to {MAX_EVAL_ITEMS} is required.")

    DATA_METRICS.mkdir(parents=True, exist_ok=True)

    users = load_users(users_file_path)
    if not users:
        raise ValueError(f"No users found in users file: {users_file_path}")

    top_categories_by_item = load_top_categories(ITEM_CATEGORY_MAPPING)

    available_baselines: List[Tuple[str, Path, Dict[str, List[str]]]] = []
    for label, candidates in BASELINE_CANDIDATES_BY_METHOD[method].items():
        baseline_path = first_existing(candidates)
        if baseline_path is None:
            raise FileNotFoundError(
                f"Missing baseline file for {method}/{label}. Checked: {', '.join(str(path) for path in candidates)}"
            )
        baseline_rank = truncate_rankings(order_rankings(load_rankings(baseline_path, users)))
        available_baselines.append((label, baseline_path, baseline_rank))

    additional_recommenders: List[Tuple[str, Path, Dict[str, List[str]]]] = []
    for label, path in ADDITIONAL_RECOMMENDER_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing recommender file: {path}")
        additional_rank = truncate_rankings(order_rankings(load_rankings(path, users)))
        additional_recommenders.append((label, path, additional_rank))

    malmr_accuracy_rank = truncate_rankings(order_rankings(load_rankings(malmr_accuracy_path, users)))
    malmr_diversity_rank = truncate_rankings(order_rankings(load_rankings(malmr_diversity_path, users)))

    compared_rankings: List[Tuple[str, Dict[str, List[str]]]] = [
        ("MALMR_accuracy", malmr_accuracy_rank),
        ("MALMR_diversity", malmr_diversity_rank),
        *[(label, ranking) for label, _, ranking in available_baselines],
        *[(label, ranking) for label, _, ranking in additional_recommenders],
    ]

    common_users = set(users)
    for _, ranking in compared_rankings:
        common_users &= set(ranking.keys())
    if not common_users:
        raise ValueError("No common users available across the provided MALMR files and the 4 baselines.")

    filtered_rankings = [
        (label, filter_rankings_to_users(ranking, common_users))
        for label, ranking in compared_rankings
    ]

    unique_items = collect_unique_items(*(ranking for _, ranking in filtered_rankings))
    raw_hierarchical_paths_by_item = load_hierarchical_paths(ITEM_METADATA, unique_items)
    hierarchical_paths_by_item = build_hierarchical_paths(
        unique_items,
        top_categories_by_item=top_categories_by_item,
        hierarchical_paths_by_item=raw_hierarchical_paths_by_item,
    )

    raw_catalog_hierarchical_paths_by_item = load_hierarchical_paths(ITEM_METADATA, top_categories_by_item.keys())
    catalog_hierarchical_paths_by_item = load_catalog_hierarchical_paths(
        top_categories_by_item=top_categories_by_item,
        hierarchical_paths_by_item=raw_catalog_hierarchical_paths_by_item,
    )
    catalog_label_count_by_level = count_catalog_labels_by_level(catalog_hierarchical_paths_by_item, levels)

    output_rows: List[Tuple[str, Dict[Tuple[int, int], str]]] = []
    for label, ranking in filtered_rankings:
        row_values: Dict[Tuple[int, int], str] = {}
        for top_k in topks:
            for level in levels:
                avg_entropy = compute_avg_normalized_hierarchical_entropy(
                    ranking,
                    top_k=top_k,
                    level=level,
                    catalog_label_count=catalog_label_count_by_level[level],
                    hierarchical_paths_by_item=hierarchical_paths_by_item,
                )
                row_values[(top_k, level)] = format_float(avg_entropy)
        output_rows.append((label, row_values))

    output_stem = infer_output_stem(malmr_accuracy_path, malmr_diversity_path)
    out_path = DATA_METRICS / f"normalized_hierarchical_shannon_entropy_{output_stem}.tsv"
    write_summary(out_path, topks=topks, levels=levels, rows=output_rows)
    print(f"Wrote {out_path} using {len(common_users)} common users.")


if __name__ == "__main__":
    main()
