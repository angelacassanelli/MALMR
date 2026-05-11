"""
Compute a position-aware intra-list diversity comparison for one method and one users-file cohort.

Compared sources:
  - one explicit MALMR accuracy file
  - one explicit MALMR diversity file
  - the four baseline files (MMR, Random, RxQuAD, xQuAD)

Output:
  - one TSV under `data/metrics/position_aware_intra_list_diversity/`
  - one row for each of:
      MALMR_accuracy, MALMR_diversity, MMR, Random, RxQuAD, xQuAD
  - one column per requested cutoff: `pa_ild_at_<k>`

Metric:
  - pairwise item distance is the same hierarchical category distance used by ILD
  - each pair is weighted by rank discount:
      w(r) = 1 / log2(r + 1)
  - position-aware ILD for one user is:
      sum_{i<j} w(i) * w(j) * d(i, j) / sum_{i<j} w(i) * w(j)
  - this gives more importance to differences among top-ranked items

Default cutoffs:
  - PA-ILD@25
  - PA-ILD@50
  - PA-ILD@100

Run:
  python3 scripts/metrics/position_aware_intra_list_diversity.py \
    --method itemknn \
    --users-file test_users_50 \
    --malmr-accuracy data/reranked/MALMR_itemknn_test_users_50_prompts_v2_hyb_llm-qwen3-5-35b-a3b-out4096_slm-qwen2-5-14b-out768_accuracy.tsv \
    --malmr-diversity data/reranked/MALMR_itemknn_test_users_50_prompts_v2_hyb_llm-qwen3-5-35b-a3b-out4096_slm-qwen2-5-14b-out768_diversity.tsv \
    --topk 25 50 100
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

DATA_PROCESSED = Path("data/processed")
DATA_RECOMMENDATIONS = Path("data/recommendations")
DATA_BASELINES = Path("data/reranking_baselines")
DATA_BASELINES_RERANKED = DATA_BASELINES / "reranked"
DATA_METRICS = Path("data/metrics/position_aware_intra_list_diversity")

ITEM_CATEGORY_MAPPING = DATA_PROCESSED / "item_category_mapping.json"
ITEM_METADATA = DATA_PROCESSED / "item_metadata.jsonl"

DEFAULT_TOPKS = [25, 50, 100]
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


def _longest_common_prefix_len(left: Sequence[str], right: Sequence[str]) -> int:
    prefix_len = 0
    for left_part, right_part in zip(left, right):
        if left_part != right_part:
            break
        prefix_len += 1
    return prefix_len


def hierarchical_category_distance(left: Sequence[str] | None, right: Sequence[str] | None) -> float | None:
    if not left or not right:
        return None
    max_depth = max(len(left), len(right))
    if max_depth == 0:
        return None
    common_depth = _longest_common_prefix_len(left, right)
    return 1.0 - (common_depth / max_depth)


def rank_discount(position: int) -> float:
    return 1.0 / math.log2(position + 1.0)


def position_aware_intra_list_diversity(
    ranked_items: Sequence[str],
    *,
    ild_paths_by_item: Dict[str, Sequence[str]],
) -> float | None:
    total_weight = 0.0
    weighted_distance_sum = 0.0

    for left_index, left_item in enumerate(ranked_items, start=1):
        left_path = ild_paths_by_item.get(left_item)
        if left_path is None:
            continue
        left_weight = rank_discount(left_index)
        for right_index in range(left_index + 1, len(ranked_items) + 1):
            right_item = ranked_items[right_index - 1]
            right_path = ild_paths_by_item.get(right_item)
            if right_path is None:
                continue
            distance = hierarchical_category_distance(left_path, right_path)
            if distance is None:
                continue
            pair_weight = left_weight * rank_discount(right_index)
            weighted_distance_sum += pair_weight * distance
            total_weight += pair_weight

    if total_weight == 0.0:
        return None
    return weighted_distance_sum / total_weight


def compute_avg_position_aware_ild(
    rankings_by_user: Dict[str, Sequence[str]],
    *,
    top_k: int,
    ild_paths_by_item: Dict[str, Sequence[str]],
) -> float | None:
    per_user_scores: list[float] = []
    for items in rankings_by_user.values():
        score = position_aware_intra_list_diversity(
            items[:top_k],
            ild_paths_by_item=ild_paths_by_item,
        )
        if score is not None:
            per_user_scores.append(score)
    return mean_or_none(per_user_scores)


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
        accuracy_prefix = accuracy_stem[:-len("_accuracy")]
        diversity_prefix = diversity_stem[:-len("_diversity")]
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


def build_ild_paths(
    items: Iterable[str],
    *,
    top_categories_by_item: Dict[str, str],
    hierarchical_paths_by_item: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    ild_paths: Dict[str, List[str]] = {}
    for item in items:
        if item in hierarchical_paths_by_item:
            ild_paths[item] = hierarchical_paths_by_item[item]
        elif item in top_categories_by_item:
            ild_paths[item] = [top_categories_by_item[item]]
    return ild_paths


def format_float(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "NA"


def write_summary(path: Path, *, topks: Sequence[int], rows: List[Tuple[str, List[str]]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["file", *[f"pa_ild_at_{top_k}" for top_k in topks]])
        for label, values in rows:
            writer.writerow([label, *values])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute a position-aware ILD comparison.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--users-file", required=True, help="Users cohort stem/path (e.g. test_users_50).")
    parser.add_argument("--malmr-accuracy", required=True, help="Path to the MALMR accuracy TSV.")
    parser.add_argument("--malmr-diversity", required=True, help="Path to the MALMR diversity TSV.")
    parser.add_argument("--topk", nargs="+", type=int, default=DEFAULT_TOPKS, help="Top-k cutoffs to evaluate.")
    args = parser.parse_args()

    method = args.method
    users_file_path = resolve_users_file_path(args.users_file)
    malmr_accuracy_path = resolve_existing_path(args.malmr_accuracy)
    malmr_diversity_path = resolve_existing_path(args.malmr_diversity)
    topks = sorted({top_k for top_k in args.topk if 1 < top_k <= MAX_EVAL_ITEMS})
    if not topks:
        raise ValueError(f"At least one top-k value between 2 and {MAX_EVAL_ITEMS} is required for PA-ILD.")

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
    hierarchical_paths_by_item = load_hierarchical_paths(ITEM_METADATA, unique_items)
    ild_paths_by_item = build_ild_paths(
        unique_items,
        top_categories_by_item=top_categories_by_item,
        hierarchical_paths_by_item=hierarchical_paths_by_item,
    )

    output_rows: List[Tuple[str, List[str]]] = []
    for label, ranking in filtered_rankings:
        values: List[str] = []
        for top_k in topks:
            avg_score = compute_avg_position_aware_ild(
                ranking,
                top_k=top_k,
                ild_paths_by_item=ild_paths_by_item,
            )
            values.append(format_float(avg_score))
        output_rows.append((label, values))

    output_stem = infer_output_stem(malmr_accuracy_path, malmr_diversity_path)
    out_path = DATA_METRICS / f"pa_ild_{output_stem}.tsv"
    write_summary(out_path, topks=topks, rows=output_rows)
    print(f"Wrote {out_path} using {len(common_users)} common users.")


if __name__ == "__main__":
    main()
