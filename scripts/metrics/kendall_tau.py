"""
Compute Kendall's tau against the base recommender for one method and one users-file cohort.

Compared sources:
  - one explicit MALMR accuracy file
  - one explicit MALMR diversity file
  - the four baseline files (MMR, Random, RxQuAD, xQuAD)

Reference ranking:
  - ItemKNN_200 for `itemknn`
  - UserKNN_200 for `userknn`

Metric:
  - for each user and each cutoff k, take the reranked top-k items from one method
  - reorder those same k items according to the base recommender order
  - compute Kendall's tau between:
      1. the base order of those same k items
      2. the reranked order
  - average tau over users

Output:
  - one TSV under `data/metrics/kendall_tau/`
  - one row for each of:
      MALMR_accuracy, MALMR_diversity, MMR, Random, RxQuAD, xQuAD
  - one column per requested cutoff:
      `kendall_tau_at_25`, `kendall_tau_at_50`, ...

Interpretation:
  - values are in [-1, 1]
  - 1 means identical order to the base recommender on those same items
  - 0 means no rank correlation
  - -1 means fully reversed order
  - lower values mean stronger reordering relative to the base recommender

Default cutoffs:
  - 25
  - 50
  - 100

Run:
  python3 scripts/metrics/kendall_tau.py \
    --method itemknn \
    --users-file test_users_50 \
    --malmr-accuracy data/reranked/MALMR_itemknn_test_users_50_prompts_v2_hyb_llm-qwen3-5-35b-a3b-out4096_slm-qwen2-5-14b-out768_accuracy.tsv \
    --malmr-diversity data/reranked/MALMR_itemknn_test_users_50_prompts_v2_hyb_llm-qwen3-5-35b-a3b-out4096_slm-qwen2-5-14b-out768_diversity.tsv \
    --topk 25 50 100
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

DATA_PROCESSED = Path("data/processed")
DATA_RECOMMENDATIONS = Path("data/recommendations")
DATA_BASELINES = Path("data/reranking_baselines")
DATA_BASELINES_RERANKED = DATA_BASELINES / "reranked"
DATA_METRICS = Path("data/metrics/kendall_tau")

DEFAULT_TOPKS = [25, 50, 100]
MAX_EVAL_ITEMS = 100
METHODS = ["itemknn", "userknn"]

BASE_RECOMMENDER_BY_METHOD = {
    "itemknn": DATA_RECOMMENDATIONS / "ItemKNN_200.tsv",
    "userknn": DATA_RECOMMENDATIONS / "UserKNN_200.tsv",
}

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


def kendall_tau(left: Sequence[str], right: Sequence[str]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    if set(left) != set(right):
        return None

    rank_left = {item: idx for idx, item in enumerate(left)}
    rank_right = {item: idx for idx, item in enumerate(right)}
    concordant = 0
    discordant = 0

    for idx in range(len(left)):
        for jdx in range(idx + 1, len(left)):
            left_item = left[idx]
            right_item = left[jdx]
            sign = (rank_left[left_item] - rank_left[right_item]) * (rank_right[left_item] - rank_right[right_item])
            if sign > 0:
                concordant += 1
            elif sign < 0:
                discordant += 1

    pair_count = len(left) * (len(left) - 1) / 2
    if pair_count == 0:
        return None
    return (concordant - discordant) / pair_count


def project_items_to_reference_order(
    reference_ranking: Sequence[str],
    selected_items: Sequence[str],
) -> List[str] | None:
    reference_positions = {item: idx for idx, item in enumerate(reference_ranking)}
    if any(item not in reference_positions for item in selected_items):
        return None
    return sorted(selected_items, key=lambda item: reference_positions[item])


def compute_avg_kendall_tau(
    base_rankings_by_user: Dict[str, Sequence[str]],
    compared_rankings_by_user: Dict[str, Sequence[str]],
    *,
    top_k: int,
) -> float | None:
    per_user_taus: list[float] = []
    for user, base_items in base_rankings_by_user.items():
        if user not in compared_rankings_by_user:
            continue
        compared_items = list(compared_rankings_by_user[user][:top_k])
        reference_items = project_items_to_reference_order(base_items, compared_items)
        if reference_items is None:
            continue
        tau = kendall_tau(reference_items, compared_items)
        if tau is not None:
            per_user_taus.append(tau)
    return mean_or_none(per_user_taus)


def format_float(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "NA"


def write_summary(path: Path, *, topks: Sequence[int], rows: List[Tuple[str, List[str]]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["file", *[f"kendall_tau_at_{top_k}" for top_k in topks]])
        for label, values in rows:
            writer.writerow([label, *values])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Kendall's tau against the base recommender.")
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
        raise ValueError(f"At least one top-k value between 2 and {MAX_EVAL_ITEMS} is required for Kendall tau.")

    base_recommender_path = BASE_RECOMMENDER_BY_METHOD[method]
    if not base_recommender_path.exists():
        raise FileNotFoundError(f"Missing base recommender file: {base_recommender_path}")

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

    base_rank = truncate_rankings(order_rankings(load_rankings(base_recommender_path, users)))
    malmr_accuracy_rank = truncate_rankings(order_rankings(load_rankings(malmr_accuracy_path, users)))
    malmr_diversity_rank = truncate_rankings(order_rankings(load_rankings(malmr_diversity_path, users)))

    compared_rankings: List[Tuple[str, Dict[str, List[str]]]] = [
        ("MALMR_accuracy", malmr_accuracy_rank),
        ("MALMR_diversity", malmr_diversity_rank),
        *[(label, ranking) for label, _, ranking in available_baselines],
        *[(label, ranking) for label, _, ranking in additional_recommenders],
    ]

    common_users = set(users) & set(base_rank.keys())
    for _, ranking in compared_rankings:
        common_users &= set(ranking.keys())
    if not common_users:
        raise ValueError("No common users available across the base recommender, MALMR files, and the 4 baselines.")

    filtered_base_rank = filter_rankings_to_users(base_rank, common_users)
    filtered_compared_rankings = [
        (label, filter_rankings_to_users(ranking, common_users))
        for label, ranking in compared_rankings
    ]

    output_rows: List[Tuple[str, List[str]]] = []
    for label, ranking in filtered_compared_rankings:
        values: List[str] = []
        for top_k in topks:
            avg_tau = compute_avg_kendall_tau(
                filtered_base_rank,
                ranking,
                top_k=top_k,
            )
            values.append(format_float(avg_tau))
        output_rows.append((label, values))

    output_stem = infer_output_stem(malmr_accuracy_path, malmr_diversity_path)
    out_path = DATA_METRICS / f"kendall_tau_{output_stem}.tsv"
    write_summary(out_path, topks=topks, rows=output_rows)
    print(f"Wrote {out_path} using {len(common_users)} common users.")


if __name__ == "__main__":
    main()
