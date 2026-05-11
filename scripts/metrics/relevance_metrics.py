"""
Compute relevance metrics for one method and one users-file cohort.

Compared sources:
  - one explicit MALMR accuracy file
  - one explicit MALMR diversity file
  - the four baseline files (MMR, Random, RxQuAD, xQuAD)

Ground truth:
  - `data/recommendations/user_item_ratings_test.tsv`

Relevance:
  - an item is relevant for a user if its test rating is greater than or equal to
    the threshold passed with `--relevance-threshold`
  - default threshold: 4.0

Metrics:
  - precision@k
  - recall@k
  - hit_ratio@k
  - ndcg@k with binary relevance

Output:
  - one TSV under `data/metrics/relevance_metrics/`
  - one row for each of:
      MALMR_accuracy, MALMR_diversity, MMR, Random, RxQuAD, xQuAD
  - one column per requested `(metric, k)` pair:
      `precision_at_25`, `recall_at_25`, ...

Run:
  python3 scripts/metrics/relevance_metrics.py \
    --method itemknn \
    --users-file test_users_50 \
    --malmr-accuracy data/reranked/MALMR_itemknn_test_users_50_prompts_v2_hyb_llm-qwen3-5-35b-a3b-out4096_slm-qwen2-5-14b-out1024_accuracy_20260508_230100.tsv \
    --malmr-diversity data/reranked/MALMR_itemknn_test_users_50_prompts_v2_hyb_llm-qwen3-5-35b-a3b-out4096_slm-qwen2-5-14b-out1024_diversity_20260508_230100.tsv \
    --topk 25 50 100
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

DATA_PROCESSED = Path("data/processed")
DATA_RECOMMENDATIONS = Path("data/recommendations")
DATA_BASELINES = Path("data/reranking_baselines")
DATA_BASELINES_RERANKED = DATA_BASELINES / "reranked"
DATA_METRICS = Path("data/metrics/relevance_metrics")

TEST_RATINGS = DATA_RECOMMENDATIONS / "user_item_ratings_test.tsv"

DEFAULT_TOPKS = [25, 50, 100]
DEFAULT_RELEVANCE_THRESHOLD = 4.0
MAX_EVAL_ITEMS = 100
METHODS = ["itemknn", "userknn"]
METRIC_NAMES = ["precision", "recall", "hit_ratio", "ndcg"]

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


def load_relevant_items(
    path: Path,
    *,
    users_filter: set[str],
    relevance_threshold: float,
) -> Dict[str, set[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing ratings file: {path}")

    relevant_by_user: Dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        first_row = next(reader, None)
        if first_row is None:
            return relevant_by_user

        has_header = "user_id" in first_row
        pending_rows: List[List[str]] = []
        if has_header:
            user_idx = first_row.index("user_id")
            item_idx = first_row.index("item_id") if "item_id" in first_row else 1
            rating_idx = first_row.index("rating") if "rating" in first_row else (2 if len(first_row) > 2 else None)
        else:
            user_idx = 0
            item_idx = 1
            rating_idx = 2 if len(first_row) > 2 else None
            pending_rows.append(first_row)

        if rating_idx is None:
            raise ValueError(f"Could not infer rating column in ratings file: {path}")

        for row in pending_rows:
            user = row[user_idx]
            if user not in users_filter:
                continue
            rating = float(row[rating_idx]) if len(row) > rating_idx else 0.0
            if rating >= relevance_threshold:
                item = row[item_idx] if len(row) > item_idx else ""
                relevant_by_user.setdefault(user, set()).add(item)

        for row in reader:
            if not row:
                continue
            user = row[user_idx]
            if user not in users_filter:
                continue
            rating = float(row[rating_idx]) if len(row) > rating_idx else 0.0
            if rating >= relevance_threshold:
                item = row[item_idx] if len(row) > item_idx else ""
                relevant_by_user.setdefault(user, set()).add(item)

    return relevant_by_user


def compute_user_metrics(
    ranking: Sequence[str],
    relevant_items: set[str],
    *,
    top_k: int,
) -> Dict[str, float] | None:
    if not relevant_items:
        return None

    top_items = list(ranking[:top_k])
    seen_relevant: set[str] = set()
    binary_relevance: list[int] = []
    hits = 0

    for item in top_items:
        if item in relevant_items and item not in seen_relevant:
            seen_relevant.add(item)
            binary_relevance.append(1)
            hits += 1
        else:
            binary_relevance.append(0)

    precision = hits / top_k if top_k > 0 else 0.0
    recall = hits / len(relevant_items)
    hit_ratio = 1.0 if hits > 0 else 0.0

    dcg = 0.0
    for position, is_relevant in enumerate(binary_relevance, start=1):
        if is_relevant:
            dcg += 1.0 / math.log2(position + 1.0)

    ideal_hits = min(top_k, len(relevant_items))
    idcg = sum(1.0 / math.log2(position + 1.0) for position in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg > 0.0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "hit_ratio": hit_ratio,
        "ndcg": ndcg,
    }


def compute_avg_relevance_metrics(
    rankings_by_user: Dict[str, Sequence[str]],
    relevant_by_user: Dict[str, set[str]],
    *,
    top_k: int,
) -> Dict[str, float | None]:
    per_metric_values: dict[str, list[float]] = {metric: [] for metric in METRIC_NAMES}

    for user, ranking in rankings_by_user.items():
        relevant_items = relevant_by_user.get(user)
        if not relevant_items:
            continue
        user_metrics = compute_user_metrics(ranking, relevant_items, top_k=top_k)
        if user_metrics is None:
            continue
        for metric_name, value in user_metrics.items():
            per_metric_values[metric_name].append(value)

    return {
        metric_name: mean_or_none(values)
        for metric_name, values in per_metric_values.items()
    }


def format_float(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "NA"


def write_summary(
    path: Path,
    *,
    topks: Sequence[int],
    rows: List[Tuple[str, Dict[Tuple[int, str], str]]],
) -> None:
    columns = [f"{metric_name}_at_{top_k}" for top_k in topks for metric_name in METRIC_NAMES]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["file", *columns])
        for label, values in rows:
            writer.writerow([label, *[values[(top_k, metric_name)] for top_k in topks for metric_name in METRIC_NAMES]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute relevance metrics for reranked outputs.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--users-file", required=True, help="Users cohort stem/path (e.g. test_users_50).")
    parser.add_argument("--malmr-accuracy", required=True, help="Path to the MALMR accuracy TSV.")
    parser.add_argument("--malmr-diversity", required=True, help="Path to the MALMR diversity TSV.")
    parser.add_argument("--ratings-file", default=str(TEST_RATINGS), help="Path to the test ratings TSV.")
    parser.add_argument(
        "--relevance-threshold",
        type=float,
        default=DEFAULT_RELEVANCE_THRESHOLD,
        help="Minimum test rating considered relevant.",
    )
    parser.add_argument("--topk", nargs="+", type=int, default=DEFAULT_TOPKS, help="Top-k cutoffs to evaluate.")
    args = parser.parse_args()

    method = args.method
    users_stem = normalize_users_file_stem(args.users_file)
    users_file_path = resolve_users_file_path(args.users_file)
    malmr_accuracy_path = resolve_existing_path(args.malmr_accuracy)
    malmr_diversity_path = resolve_existing_path(args.malmr_diversity)
    ratings_file_path = resolve_existing_path(args.ratings_file)
    topks = sorted({top_k for top_k in args.topk if 0 < top_k <= MAX_EVAL_ITEMS})
    if not topks:
        raise ValueError(f"At least one positive top-k value up to {MAX_EVAL_ITEMS} is required.")

    DATA_METRICS.mkdir(parents=True, exist_ok=True)

    users = load_users(users_file_path)
    if not users:
        raise ValueError(f"No users found in users file: {users_file_path}")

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
    relevant_by_user = load_relevant_items(
        ratings_file_path,
        users_filter=users,
        relevance_threshold=args.relevance_threshold,
    )

    compared_rankings: List[Tuple[str, Dict[str, List[str]]]] = [
        ("MALMR_accuracy", malmr_accuracy_rank),
        ("MALMR_diversity", malmr_diversity_rank),
        *[(label, ranking) for label, _, ranking in available_baselines],
        *[(label, ranking) for label, _, ranking in additional_recommenders],
    ]

    common_users = set(users) & set(relevant_by_user.keys())
    for _, ranking in compared_rankings:
        common_users &= set(ranking.keys())
    if not common_users:
        raise ValueError("No common users available across the MALMR files, baselines, and test ratings.")

    filtered_rankings = [
        (label, filter_rankings_to_users(ranking, common_users))
        for label, ranking in compared_rankings
    ]
    filtered_relevant_by_user = {user: relevant_by_user[user] for user in common_users}

    output_rows: List[Tuple[str, Dict[Tuple[int, str], str]]] = []
    for label, ranking in filtered_rankings:
        metric_values: Dict[Tuple[int, str], str] = {}
        for top_k in topks:
            averages = compute_avg_relevance_metrics(
                ranking,
                filtered_relevant_by_user,
                top_k=top_k,
            )
            for metric_name in METRIC_NAMES:
                metric_values[(top_k, metric_name)] = format_float(averages[metric_name])
        output_rows.append((label, metric_values))

    output_stem = infer_output_stem(malmr_accuracy_path, malmr_diversity_path)
    out_path = DATA_METRICS / f"relevance_metrics_{output_stem}.tsv"
    write_summary(out_path, topks=topks, rows=output_rows)
    print(
        "Wrote "
        f"{out_path} using {len(common_users)} common users, "
        f"ratings={ratings_file_path}, threshold={args.relevance_threshold}, users={users_stem}."
    )


if __name__ == "__main__":
    main()
