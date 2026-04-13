"""
Compute least-popular exposure metrics for one method and one users-file cohort.

Input MALMR file is resolved from CLI args as:
  data/reranked/MALMR_<method>_<users_file>[ _<prompt>][ _<run_suffix>].tsv

Least-popular item selection:
  - users_file contains "user_quartiles" or "users_with_least_popular_interactions":
      use 5%, 10%, and 15% least-popular items among unique MALMR items.
  - users_file contains "users_with_least_popular_recommendations":
      use items listed in data/processed/least_popular_items_for_recommendations_<method>.tsv.

Outputs:
  - data/metrics/least_popular_exposure/top10/least_popular_exposure_top10_<method>_<users_file>[ _<prompt>][ _<run_suffix>].tsv
  - data/metrics/least_popular_exposure/top5/least_popular_exposure_top5_<method>_<users_file>[ _<prompt>][ _<run_suffix>].tsv

Output columns and meaning:
  Common columns (both top10 and top5 outputs):
  - users_file:
      users cohort stem used for filtering user ids.
  - least_popular_rule:
      item-selection rule ("5pct", "10pct", "15pct", or "recommendations_file").
  - least_popular_items:
      number of selected least-popular items in this rule.
  - file:
      evaluated ranking file (base method, MALMR, or baseline).

  Top-K exposure columns (K=10 for top10 file, K=5 for top5 file):
  - exposure_topK_count:
      total number of times selected items appear in top-K across all lists.
      This is an absolute occurrence count (not unique-item count).
  - exposure_topK_ratio:
      normalized exposure = exposure_topK_count / total_topK_slots,
      where total_topK_slots is the total number of examined positions over all lists.
  - exposure_topK_upper_bound_count:
      best-case upper bound based on items available in each list.
      For each list, let m = number of selected items present in that list.
      Per-list upper bound is min(m, K). Sum over all lists.
  - exposure_topK_upper_bound_ratio:
      normalized upper bound = exposure_topK_upper_bound_count / total_topK_slots.
  - items_with_exposure_topK:
      number of selected items that appear at least once in top-K.
  - items_without_exposure_topK:
      number of selected items that never appear in top-K.
  - exposure_per_item_histogram_topK:
      distribution "x:y|...".
      x = number of top-K occurrences for an item,
      y = number of selected items with exactly x occurrences.
      Example: "0:21|1:7|2:1" means 21 items never appear, 7 appear once, 1 appears twice.

Run:
  python3 scripts/metrics/least_popular_exposure.py \
    --method itemknn \
    --users-file user_quartiles_sampled

  python3 scripts/metrics/least_popular_exposure.py \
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
DATA_METRICS = Path("data/metrics/least_popular_exposure")
DATA_METRICS_TOP10 = DATA_METRICS / "top10"
DATA_METRICS_TOP5 = DATA_METRICS / "top5"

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
class ExposureMetrics:
    exposure_topk_count: int
    total_topk_slots: int
    exposure_topk_ratio: float
    exposure_topk_upper_bound_count: int
    exposure_topk_upper_bound_ratio: float
    items_with_exposure: int
    items_without_exposure: int
    exposure_per_item_histogram: Dict[int, int]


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


def compute_exposure_topk(ordered: Dict[str, List[str]], least_pop: set[str], k: int) -> ExposureMetrics:
    hit_topk = 0
    total_topk = 0
    upper_bound_count = 0
    item_exposure_counts = {item_id: 0 for item_id in least_pop}
    for items in ordered.values():
        topk = items[:k]
        total_topk += len(topk)
        m_in_list = len(set(items).intersection(least_pop))
        upper_bound_count += min(m_in_list, k)
        for it in topk:
            if it in least_pop:
                hit_topk += 1
                item_exposure_counts[it] += 1
    ratio = (hit_topk / total_topk) if total_topk > 0 else 0.0
    upper_bound_ratio = (upper_bound_count / total_topk) if total_topk > 0 else 0.0
    exposure_per_item_histogram: Dict[int, int] = {}
    for count in item_exposure_counts.values():
        exposure_per_item_histogram[count] = exposure_per_item_histogram.get(count, 0) + 1
    items_without_exposure = exposure_per_item_histogram.get(0, 0)
    items_with_exposure = len(least_pop) - items_without_exposure
    return ExposureMetrics(
        exposure_topk_count=hit_topk,
        total_topk_slots=total_topk,
        exposure_topk_ratio=ratio,
        exposure_topk_upper_bound_count=upper_bound_count,
        exposure_topk_upper_bound_ratio=upper_bound_ratio,
        items_with_exposure=items_with_exposure,
        items_without_exposure=items_without_exposure,
        exposure_per_item_histogram=exposure_per_item_histogram,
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
    parser = argparse.ArgumentParser(description="Compute least-popular exposure metrics.")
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

    DATA_METRICS_TOP10.mkdir(parents=True, exist_ok=True)
    DATA_METRICS_TOP5.mkdir(parents=True, exist_ok=True)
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
        hit10_out = DATA_METRICS_TOP10 / (
            f"least_popular_exposure_top10_{method}_{users_stem}{prompt_suffix}{malmr_variant_suffix}.tsv"
        )
        hit5_out = DATA_METRICS_TOP5 / (
            f"least_popular_exposure_top5_{method}_{users_stem}{prompt_suffix}{malmr_variant_suffix}.tsv"
        )
        method_items = iter_items_in_file(ref_path)
        if not method_items:
            raise ValueError(f"No items found in reference file: {ref_path}")
        least_pop_sets = build_least_popular_sets(users_stem, method, method_items, item_counts)
        malmr_ordered = order_rankings(load_rankings(ref_path, users_filter=users_filter))

        with hit10_out.open("w", encoding="utf-8", newline="") as h10f, hit5_out.open("w", encoding="utf-8", newline="") as h5f:
            w10 = csv.writer(h10f, delimiter="\t")
            w5 = csv.writer(h5f, delimiter="\t")
            w10.writerow(
                [
                    "users_file",
                    "least_popular_rule",
                    "least_popular_items",
                    "file",
                    "exposure_top10_count",
                    "exposure_top10_ratio",
                    "exposure_top10_upper_bound_count",
                    "exposure_top10_upper_bound_ratio",
                    "items_with_exposure_top10",
                    "items_without_exposure_top10",
                    "exposure_per_item_histogram_top10",
                ]
            )
            w5.writerow(
                [
                    "users_file",
                    "least_popular_rule",
                    "least_popular_items",
                    "file",
                    "exposure_top5_count",
                    "exposure_top5_ratio",
                    "exposure_top5_upper_bound_count",
                    "exposure_top5_upper_bound_ratio",
                    "items_with_exposure_top5",
                    "items_without_exposure_top5",
                    "exposure_per_item_histogram_top5",
                ]
            )

            for rule, least_pop in least_pop_sets:
                least_count = len(least_pop)
                rec10 = compute_exposure_topk(rec_ordered, least_pop, 10)
                rec5 = compute_exposure_topk(rec_ordered, least_pop, 5)
                w10.writerow(
                    [
                        users_stem,
                        rule,
                        least_count,
                        method_path.name,
                        rec10.exposure_topk_count,
                        f"{rec10.exposure_topk_ratio:.6f}",
                        rec10.exposure_topk_upper_bound_count,
                        f"{rec10.exposure_topk_upper_bound_ratio:.6f}",
                        rec10.items_with_exposure,
                        rec10.items_without_exposure,
                        histogram_to_string(rec10.exposure_per_item_histogram),
                    ]
                )
                w5.writerow(
                    [
                        users_stem,
                        rule,
                        least_count,
                        method_path.name,
                        rec5.exposure_topk_count,
                        f"{rec5.exposure_topk_ratio:.6f}",
                        rec5.exposure_topk_upper_bound_count,
                        f"{rec5.exposure_topk_upper_bound_ratio:.6f}",
                        rec5.items_with_exposure,
                        rec5.items_without_exposure,
                        histogram_to_string(rec5.exposure_per_item_histogram),
                    ]
                )

                mal10 = compute_exposure_topk(malmr_ordered, least_pop, 10)
                mal5 = compute_exposure_topk(malmr_ordered, least_pop, 5)
                w10.writerow(
                    [
                        users_stem,
                        rule,
                        least_count,
                        ref_path.name,
                        mal10.exposure_topk_count,
                        f"{mal10.exposure_topk_ratio:.6f}",
                        mal10.exposure_topk_upper_bound_count,
                        f"{mal10.exposure_topk_upper_bound_ratio:.6f}",
                        mal10.items_with_exposure,
                        mal10.items_without_exposure,
                        histogram_to_string(mal10.exposure_per_item_histogram),
                    ]
                )
                w5.writerow(
                    [
                        users_stem,
                        rule,
                        least_count,
                        ref_path.name,
                        mal5.exposure_topk_count,
                        f"{mal5.exposure_topk_ratio:.6f}",
                        mal5.exposure_topk_upper_bound_count,
                        f"{mal5.exposure_topk_upper_bound_ratio:.6f}",
                        mal5.items_with_exposure,
                        mal5.items_without_exposure,
                        histogram_to_string(mal5.exposure_per_item_histogram),
                    ]
                )

                for bpath, b_ordered in baseline_ordered:
                    b10 = compute_exposure_topk(b_ordered, least_pop, 10)
                    b5 = compute_exposure_topk(b_ordered, least_pop, 5)
                    w10.writerow(
                        [
                            users_stem,
                            rule,
                            least_count,
                            bpath.name,
                            b10.exposure_topk_count,
                            f"{b10.exposure_topk_ratio:.6f}",
                            b10.exposure_topk_upper_bound_count,
                            f"{b10.exposure_topk_upper_bound_ratio:.6f}",
                            b10.items_with_exposure,
                            b10.items_without_exposure,
                            histogram_to_string(b10.exposure_per_item_histogram),
                        ]
                    )
                    w5.writerow(
                        [
                            users_stem,
                            rule,
                            least_count,
                            bpath.name,
                            b5.exposure_topk_count,
                            f"{b5.exposure_topk_ratio:.6f}",
                            b5.exposure_topk_upper_bound_count,
                            f"{b5.exposure_topk_upper_bound_ratio:.6f}",
                            b5.items_with_exposure,
                            b5.items_without_exposure,
                            histogram_to_string(b5.exposure_per_item_histogram),
                        ]
                    )

        print(f"✅ Saved least_popular_exposure metrics to: {hit10_out}")
        print(f"✅ Saved least_popular_exposure metrics to: {hit5_out}")


if __name__ == "__main__":
    main()
