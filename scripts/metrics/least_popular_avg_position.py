"""
Compute average position of least-popular items for one method and one users-file cohort.

Input MALMR file is resolved from CLI args as:
  data/reranked/MALMR_<method>_<users_file>[ _<prompt>][ _<run_suffix>].tsv

Least-popular item selection:
  - users_file contains "user_quartiles" or "users_with_least_popular_interactions":
      use 5%, 10%, and 15% least-popular items among unique MALMR items.
  - users_file contains "users_with_least_popular_recommendations":
      use items listed in data/processed/least_popular_items_for_recommendations_<method>.tsv.

Outputs:
  - data/metrics/avg_position/least_popular_avg_position_<method>_<users_file>[ _<prompt>][ _<run_suffix>].tsv

Output columns and meaning:
  - users_file:
      users cohort stem used for filtering user ids.
  - least_popular_rule:
      item-selection rule ("5pct", "10pct", "15pct", or "recommendations_file").
  - least_popular_items:
      number of selected least-popular items in this rule.
  - file:
      evaluated ranking file (base method, MALMR, or baseline).
  - least_pop_count:
      total count of least-popular occurrences found in top-20 across all evaluated lists.
  - avg_position:
      alias of avg_position_global (kept for backward compatibility).
  - avg_position_global:
      global average position over all least-popular occurrences in top-20.
      Formula: sum(all positions) / number_of_occurrences.
      Lower is better (items are higher in the ranking).
  - avg_position_upper_bound:
      alias of avg_position_upper_bound_global (kept for backward compatibility).
  - avg_position_upper_bound_global:
      best-case lower bound on position average given each list's available least-popular items.
      For each list, let m = number of selected items present in that list.
      Best case positions are 1..m, so best sum for that list is m*(m+1)/2.
      Global bound = sum(best sums over lists) / sum(m over lists with m>0).
  - lists_total:
      number of user lists evaluated.
  - lists_with_least_pop:
      number of lists with at least one selected item in top-20.
  - lists_with_zero_least_pop:
      number of lists with no selected item in top-20.
  - least_pop_per_list_histogram:
      distribution "x:y|...".
      x = number of selected items in a list (top-20),
      y = number of lists with exactly x items.
      Example: "0:583|1:11|2:3" means 583 lists have 0, 11 lists have 1, 3 lists have 2.

Run:
  python3 scripts/metrics/least_popular_avg_position.py \
    --method itemknn \
    --users-file user_quartiles_sampled

  python3 scripts/metrics/least_popular_avg_position.py \
    --method itemknn \
    --users-file user_quartiles_sampled \
    --prompt prompts_v3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DATA_PROCESSED = Path("data/processed")
DATA_RECOMMENDATIONS = Path("data/recommendations")
DATA_RERANKED = Path("data/reranked")
DATA_BASELINES = Path("data/reranking_baselines")
DATA_METRICS = Path("data/metrics/avg_position")

ITEM_COUNT_MAPPING = DATA_PROCESSED / "item_count_mapping.json"
LEAST_ITEMS_OUTPUT_PREFIX = DATA_PROCESSED / "least_popular_items_for_recommendations_"
LEAST_POPULAR_PERCENTAGES = [5, 10, 15]
DEFAULT_PROMPT = "prompts_v3"
PROMPT_VARIANTS = ["prompts_v1", "prompts_v2", "prompts_v3"]
METHODS = ["itemknn", "userknn"]

INPUT_METHOD_FILES = {
    "itemknn": DATA_RECOMMENDATIONS / "ItemKNN.tsv",
    "userknn": DATA_RECOMMENDATIONS / "UserKNN.tsv"    
}

BASELINES_BY_METHOD = {
    "itemknn": [
        DATA_BASELINES / "ItemKNN_MMR.tsv",
        DATA_BASELINES / "ItemKNN_Random.tsv",
        DATA_BASELINES / "ItemKNN_RxQuAD.tsv",
        DATA_BASELINES / "ItemKNN_xQuAD.tsv",
    ],
    "userknn": [
        DATA_BASELINES / "UserKNN_MMR.tsv",
        DATA_BASELINES / "UserKNN_Random.tsv",
        DATA_BASELINES / "UserKNN_RxQuAD.tsv",
        DATA_BASELINES / "UserKNN_xQuAD.tsv",
    ]
}


@dataclass
class AvgPosMetrics:
    least_pop_count: int
    avg_position_global: float | None
    avg_position_upper_bound_global: float | None
    lists_total: int
    lists_with_least_pop: int
    per_list_histogram: Dict[int, int]


def normalize_users_file_stem(value: str) -> str:
    s = value.strip()
    if s.endswith(".tsv"):
        s = Path(s).stem
    else:
        s = Path(s).name
    return s


def resolve_users_file_path(value: str) -> Path:
    raw = Path(value)
    candidates = [raw]
    if raw.suffix != ".tsv":
        candidates.append(Path(f"{value}.tsv"))
    candidates.append(DATA_PROCESSED / raw.name)
    if raw.suffix != ".tsv":
        candidates.append(DATA_PROCESSED / f"{raw.name}.tsv")
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing users file: {value}")


def resolve_malmr_paths(method: str, users_stem: str, prompt: str | None) -> List[Tuple[Path, str]]:
    prompt_suffix = f"_{prompt}" if prompt else ""
    base_stem = f"MALMR_{method}_{users_stem}{prompt_suffix}"
    resolved_by_suffix: Dict[str, Path] = {}

    exact = DATA_RERANKED / f"{base_stem}.tsv"
    if exact.exists():
        resolved_by_suffix[""] = exact

    for match in sorted(
        p for p in DATA_RERANKED.glob(f"{base_stem}_*.tsv")
        if p.is_file() and not p.name.endswith("_error_counts.tsv")
    ):
        resolved_by_suffix[match.stem[len(base_stem):]] = match

    if not resolved_by_suffix:
        raise FileNotFoundError(f"Missing MALMR reference file matching: {DATA_RERANKED / (base_stem + '*.tsv')}")
    return [(path, suffix) for suffix, path in sorted(resolved_by_suffix.items())]


def load_item_counts(path: Path) -> Dict[str, int]:
    if not path.exists():
        raise FileNotFoundError(f"Missing item_count_mapping: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_users(path: Path) -> set[str]:
    users = set()
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header and "user_id" in header:
            uid_idx = header.index("user_id")
        else:
            uid_idx = 0
            if header:
                users.add(header[uid_idx])
        for row in reader:
            if row:
                users.add(row[uid_idx])
    return users


def load_rankings(path: Path, *, users_filter: set[str] | None = None) -> Dict[str, List[Tuple[str, float]]]:
    rankings: Dict[str, List[Tuple[str, float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        has_header = header and "user_id" in header
        if has_header:
            uid_idx = header.index("user_id")
            item_idx = header.index("item_id") if "item_id" in header else 1
            score_idx = header.index("rank") if "rank" in header else (2 if len(header) > 2 else None)
        else:
            uid_idx = 0
            item_idx = 1
            score_idx = 2 if header and len(header) > 2 else None
            if header:
                user = header[uid_idx]
                if users_filter is None or user in users_filter:
                    item = header[item_idx] if len(header) > 1 else ""
                    score = float(header[score_idx]) if score_idx is not None and len(header) > 2 else 0.0
                    rankings.setdefault(user, []).append((item, score))

        for row in reader:
            if not row:
                continue
            user = row[uid_idx]
            if users_filter is not None and user not in users_filter:
                continue
            item = row[item_idx] if len(row) > item_idx else ""
            score = float(row[score_idx]) if score_idx is not None and len(row) > score_idx else 0.0
            rankings.setdefault(user, []).append((item, score))
    return rankings


def order_rankings(ranking: Dict[str, List[Tuple[str, float]]]) -> Dict[str, List[str]]:
    ordered: Dict[str, List[str]] = {}
    for user, items in ranking.items():
        items_sorted = sorted(items, key=lambda x: x[1], reverse=True)
        ordered[user] = [item for item, _ in items_sorted]
    return ordered


def compute_avg_position_top20(ordered: Dict[str, List[str]], least_pop: set[str]) -> AvgPosMetrics:
    positions: List[int] = []
    per_list_histogram: Dict[int, int] = {}
    best_sum_positions = 0.0
    for items in ordered.values():
        least_pop_in_list = 0
        sum_positions_in_list = 0.0
        for idx, it in enumerate(items[:20], start=1):
            if it in least_pop:
                positions.append(idx)
                sum_positions_in_list += idx
                least_pop_in_list += 1
        if least_pop_in_list > 0:
            best_mean = (least_pop_in_list + 1) / 2.0
            best_sum_positions += least_pop_in_list * best_mean
        per_list_histogram[least_pop_in_list] = per_list_histogram.get(least_pop_in_list, 0) + 1
    count = len(positions)
    avg_pos_global = (sum(positions) / count) if count else None
    avg_pos_upper_bound_global = (best_sum_positions / count) if count else None
    lists_total = len(ordered)
    lists_with_least_pop = sum(v for k, v in per_list_histogram.items() if k > 0)
    return AvgPosMetrics(
        least_pop_count=count,
        avg_position_global=avg_pos_global,
        avg_position_upper_bound_global=avg_pos_upper_bound_global,
        lists_total=lists_total,
        lists_with_least_pop=lists_with_least_pop,
        per_list_histogram=per_list_histogram,
    )


def histogram_to_string(hist: Dict[int, int]) -> str:
    return "|".join(f"{k}:{hist[k]}" for k in sorted(hist))


def least_popular_from_method_items(method_items: set[str], item_counts: Dict[str, int], n: int) -> set[str]:
    candidates = [(item_counts[i], i) for i in method_items if i in item_counts]
    candidates.sort(key=lambda x: (x[0], x[1]))
    return {item_id for _, item_id in candidates[:n]}


def least_popular_from_method_items_percent(
    method_items: set[str], item_counts: Dict[str, int], percent: int
) -> set[str]:
    candidates = [(item_counts[i], i) for i in method_items if i in item_counts]
    candidates.sort(key=lambda x: (x[0], x[1]))
    n = max(1, math.ceil(len(candidates) * (percent / 100.0)))
    return {item_id for _, item_id in candidates[:n]}


def load_least_popular_items_for_recommendations(method: str) -> set[str]:
    path = Path(f"{LEAST_ITEMS_OUTPUT_PREFIX}{method}.tsv")
    if not path.exists():
        raise FileNotFoundError(f"Missing least-popular recommendations items file: {path}")
    items = set()
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        has_header = header and "item_id" in header
        idx = header.index("item_id") if has_header else 0
        if header and not has_header and len(header) > idx:
            items.add(header[idx])
        for row in reader:
            if row and len(row) > idx:
                items.add(row[idx])
    return items


def build_least_popular_sets(
    users_stem: str, method: str, method_items: set[str], item_counts: Dict[str, int]
) -> List[Tuple[str, set[str]]]:
    stem = users_stem.lower()
    if "users_with_least_popular_recommendations" in stem:
        items = load_least_popular_items_for_recommendations(method)
        return [("recommendations_file", items)]
    if "user_quartiles" in stem or "users_with_least_popular_interactions" in stem:
        return [
            (f"{pct}pct", least_popular_from_method_items_percent(method_items, item_counts, pct))
            for pct in LEAST_POPULAR_PERCENTAGES
        ]
    raise ValueError(
        "Unsupported users-file cohort for least-popular item selection. "
        "Expected 'user_quartiles*', 'users_with_least_popular_interactions*', "
        "or 'users_with_least_popular_recommendations*'."
    )


def iter_items_in_file(path: Path) -> set[str]:
    items = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] != "item_id":
                items.add(parts[1])
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute least-popular avg-position metrics.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--users-file", required=True, help="Users cohort stem/path (e.g. user_quartiles_sampled).")
    parser.add_argument("--prompt", choices=PROMPT_VARIANTS, default=DEFAULT_PROMPT)
    args = parser.parse_args()

    method = args.method
    users_stem = normalize_users_file_stem(args.users_file)
    users_file_path = resolve_users_file_path(args.users_file)
    prompt_suffix = f"_{args.prompt}" if args.prompt else ""

    method_path = INPUT_METHOD_FILES[method]

    if not method_path.exists():
        raise FileNotFoundError(f"Missing method file: {method_path}")

    DATA_METRICS.mkdir(parents=True, exist_ok=True)
    users_filter = load_users(users_file_path)
    if not users_filter:
        raise ValueError(f"No users found in users file: {users_file_path}")

    item_counts = load_item_counts(ITEM_COUNT_MAPPING)
    rec_ordered = order_rankings(load_rankings(method_path, users_filter=users_filter))
    baseline_ordered = []
    for bpath in BASELINES_BY_METHOD.get(method, []):
        if bpath.exists():
            baseline_ordered.append((bpath, order_rankings(load_rankings(bpath, users_filter=users_filter))))

    for ref_path, malmr_variant_suffix in resolve_malmr_paths(method, users_stem, args.prompt):
        avg_out = DATA_METRICS / (
            f"least_popular_avg_position_{method}_{users_stem}{prompt_suffix}{malmr_variant_suffix}.tsv"
        )
        method_items = iter_items_in_file(ref_path)
        if not method_items:
            raise ValueError(f"No items found in reference file: {ref_path}")
        least_pop_sets = build_least_popular_sets(users_stem, method, method_items, item_counts)
        malmr_ordered = order_rankings(load_rankings(ref_path, users_filter=users_filter))

        with avg_out.open("w", encoding="utf-8", newline="") as avg_f:
            w = csv.writer(avg_f, delimiter="\t")
            w.writerow(
                [
                    "users_file",
                    "least_popular_rule",
                    "least_popular_items",
                    "file",
                    "least_pop_count",
                    "avg_position",
                    "avg_position_global",
                    "avg_position_upper_bound",
                    "avg_position_upper_bound_global",
                    "lists_total",
                    "lists_with_least_pop",
                    "lists_with_zero_least_pop",
                    "least_pop_per_list_histogram",
                ]
            )

            for rule, least_pop in least_pop_sets:
                least_count = len(least_pop)
                rec_avg = compute_avg_position_top20(rec_ordered, least_pop)
                w.writerow(
                    [
                        users_stem,
                        rule,
                        least_count,
                        method_path.name,
                        rec_avg.least_pop_count,
                        f"{rec_avg.avg_position_global:.6f}" if rec_avg.avg_position_global is not None else "NA",
                        f"{rec_avg.avg_position_global:.6f}" if rec_avg.avg_position_global is not None else "NA",
                        f"{rec_avg.avg_position_upper_bound_global:.6f}" if rec_avg.avg_position_upper_bound_global is not None else "NA",
                        f"{rec_avg.avg_position_upper_bound_global:.6f}" if rec_avg.avg_position_upper_bound_global is not None else "NA",
                        rec_avg.lists_total,
                        rec_avg.lists_with_least_pop,
                        rec_avg.per_list_histogram.get(0, 0),
                        histogram_to_string(rec_avg.per_list_histogram),
                    ]
                )

                malmr_avg = compute_avg_position_top20(malmr_ordered, least_pop)
                w.writerow(
                    [
                        users_stem,
                        rule,
                        least_count,
                        ref_path.name,
                        malmr_avg.least_pop_count,
                        f"{malmr_avg.avg_position_global:.6f}" if malmr_avg.avg_position_global is not None else "NA",
                        f"{malmr_avg.avg_position_global:.6f}" if malmr_avg.avg_position_global is not None else "NA",
                        f"{malmr_avg.avg_position_upper_bound_global:.6f}" if malmr_avg.avg_position_upper_bound_global is not None else "NA",
                        f"{malmr_avg.avg_position_upper_bound_global:.6f}" if malmr_avg.avg_position_upper_bound_global is not None else "NA",
                        malmr_avg.lists_total,
                        malmr_avg.lists_with_least_pop,
                        malmr_avg.per_list_histogram.get(0, 0),
                        histogram_to_string(malmr_avg.per_list_histogram),
                    ]
                )

                for bpath, b_ordered in baseline_ordered:
                    b_avg = compute_avg_position_top20(b_ordered, least_pop)
                    w.writerow(
                        [
                            users_stem,
                            rule,
                            least_count,
                            bpath.name,
                            b_avg.least_pop_count,
                            f"{b_avg.avg_position_global:.6f}" if b_avg.avg_position_global is not None else "NA",
                            f"{b_avg.avg_position_global:.6f}" if b_avg.avg_position_global is not None else "NA",
                            f"{b_avg.avg_position_upper_bound_global:.6f}" if b_avg.avg_position_upper_bound_global is not None else "NA",
                            f"{b_avg.avg_position_upper_bound_global:.6f}" if b_avg.avg_position_upper_bound_global is not None else "NA",
                            b_avg.lists_total,
                            b_avg.lists_with_least_pop,
                            b_avg.per_list_histogram.get(0, 0),
                            histogram_to_string(b_avg.per_list_histogram),
                        ]
                    )

        print(f"✅ Saved avg position metrics to: {avg_out}")


if __name__ == "__main__":
    main()
