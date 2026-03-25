"""
Compute least-popular exposure metrics on top-20 and on a configurable top-k for a recommendation file.

Differences from least_popular_exposure.py:
  - works only on a recommendation file (no MALMR or reranked inputs required)
  - uses the same users selected by --users-file
  - for "user_quartiles*" and "users_with_least_popular_interactions*":
      least-popular items are the 5%, 10%, and 15% least-popular items among the
      unique items that appear in the filtered recommendation lists
  - for "users_with_least_popular_recommendations*":
      least-popular set is all unique items that appear in the filtered recommendation lists

Outputs:
  - data/metrics/least_popular_exposure_top20/least_popular_exposure_top20_<backbone_file_stem>_<users_file>.tsv
  - data/metrics/least_popular_exposure_top<k>/least_popular_exposure_top<k>_<backbone_file_stem>_<users_file>.tsv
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
DATA_METRICS_TOP20 = Path("data/metrics/least_popular_exposure_top20")
DATA_METRICS_TOP_PREFIX = Path("data/metrics")

ITEM_COUNT_MAPPING = DATA_PROCESSED / "item_count_mapping.json"
LEAST_ITEMS_OUTPUT_PREFIX = DATA_PROCESSED / "least_popular_items_for_recommendations_"
LEAST_POPULAR_PERCENTAGES = [5, 10, 15]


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


def resolve_backbone_file_path(value: str) -> Path:
    raw = Path(value)
    candidates = [raw, DATA_RECOMMENDATIONS / raw.name]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing backbone file: {value}")


def load_item_counts(path: Path) -> Dict[str, int]:
    if not path.exists():
        raise FileNotFoundError(f"Missing item_count_mapping: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_least_popular_items_for_recommendations(backbone_stem: str) -> set[str]:
    path = Path(f"{LEAST_ITEMS_OUTPUT_PREFIX}{backbone_stem}.tsv")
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


def unique_items_in_rankings(ordered: Dict[str, List[str]]) -> set[str]:
    items = set()
    for ranked_items in ordered.values():
        items.update(ranked_items)
    return items


def least_popular_from_items_percent(method_items: set[str], item_counts: Dict[str, int], percent: int) -> set[str]:
    candidates = [(item_counts[i], i) for i in method_items if i in item_counts]
    candidates.sort(key=lambda x: (x[0], x[1]))
    n = max(1, math.ceil(len(candidates) * (percent / 100.0)))
    return {item_id for _, item_id in candidates[:n]}


def build_least_popular_sets(
    users_stem: str, backbone_stem: str, method_items: set[str], item_counts: Dict[str, int]
) -> List[Tuple[str, set[str]]]:
    stem = users_stem.lower()
    if "users_with_least_popular_recommendations" in stem:
        return [("recommendations_file", load_least_popular_items_for_recommendations(backbone_stem))]
    if "user_quartiles" in stem or "users_with_least_popular_interactions" in stem:
        return [
            (f"{pct}pct", least_popular_from_items_percent(method_items, item_counts, pct))
            for pct in LEAST_POPULAR_PERCENTAGES
        ]
    raise ValueError(
        "Unsupported users-file cohort for least-popular item selection. "
        "Expected 'user_quartiles*', 'users_with_least_popular_interactions*', "
        "or 'users_with_least_popular_recommendations*'."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute least-popular exposure metrics on top-20 and top-k.")
    parser.add_argument("--backbone-file", required=True, help="Recommendation file path/name (e.g. userknn_200.tsv).")
    parser.add_argument("--users-file", required=True, help="Users cohort stem/path (e.g. user_quartiles_sampled).")
    parser.add_argument("--topk", type=int, default=200, help="Main cutoff K for exposure@K output.")
    args = parser.parse_args()

    users_stem = normalize_users_file_stem(args.users_file)
    users_file_path = resolve_users_file_path(args.users_file)
    backbone_path = resolve_backbone_file_path(args.backbone_file)
    backbone_stem = backbone_path.stem
    if args.topk <= 0:
        raise ValueError("--topk must be > 0")
    out_top20_path = DATA_METRICS_TOP20 / f"least_popular_exposure_top20_{backbone_stem}_{users_stem}.tsv"
    main_metrics_dir = DATA_METRICS_TOP_PREFIX / f"least_popular_exposure_top{args.topk}"
    out_topk_path = main_metrics_dir / f"least_popular_exposure_top{args.topk}_{backbone_stem}_{users_stem}.tsv"

    if not backbone_path.exists():
        raise FileNotFoundError(f"Missing backbone file: {backbone_path}")

    DATA_METRICS_TOP20.mkdir(parents=True, exist_ok=True)
    main_metrics_dir.mkdir(parents=True, exist_ok=True)
    users_filter = load_users(users_file_path)
    if not users_filter:
        raise ValueError(f"No users found in users file: {users_file_path}")

    item_counts = load_item_counts(ITEM_COUNT_MAPPING)
    ordered = order_rankings(load_rankings(backbone_path, users_filter=users_filter))
    if not ordered:
        raise ValueError(f"No rankings found in backbone file for selected users: {backbone_path}")

    method_items = unique_items_in_rankings(ordered)
    if not method_items:
        raise ValueError(f"No items found in backbone file for selected users: {backbone_path}")
    least_pop_sets = build_least_popular_sets(users_stem, backbone_stem, method_items, item_counts)

    with (
        out_top20_path.open("w", encoding="utf-8", newline="") as out20_f,
        out_topk_path.open("w", encoding="utf-8", newline="") as outk_f,
    ):
        writer20 = csv.writer(out20_f, delimiter="\t")
        writerk = csv.writer(outk_f, delimiter="\t")
        writer20.writerow(
            [
                "users_file",
                "least_popular_rule",
                "least_popular_items",
                "file",
                "exposure_top20_count",
                "exposure_top20_ratio",
                "exposure_top20_upper_bound_count",
                "exposure_top20_upper_bound_ratio",
                "items_with_exposure_top20",
                "items_without_exposure_top20",
                "exposure_per_item_histogram_top20",
            ]
        )
        writerk.writerow(
            [
                "users_file",
                "least_popular_rule",
                "least_popular_items",
                "file",
                f"exposure_top{args.topk}_count",
                f"exposure_top{args.topk}_ratio",
                f"exposure_top{args.topk}_upper_bound_count",
                f"exposure_top{args.topk}_upper_bound_ratio",
                f"items_with_exposure_top{args.topk}",
                f"items_without_exposure_top{args.topk}",
                f"exposure_per_item_histogram_top{args.topk}",
            ]
        )

        for rule, least_pop in least_pop_sets:
            metrics20 = compute_exposure_topk(ordered, least_pop, 20)
            metricsk = compute_exposure_topk(ordered, least_pop, args.topk)
            writer20.writerow(
                [
                    users_stem,
                    rule,
                    len(least_pop),
                    backbone_path.name,
                    metrics20.exposure_topk_count,
                    f"{metrics20.exposure_topk_ratio:.6f}",
                    metrics20.exposure_topk_upper_bound_count,
                    f"{metrics20.exposure_topk_upper_bound_ratio:.6f}",
                    metrics20.items_with_exposure,
                    metrics20.items_without_exposure,
                    histogram_to_string(metrics20.exposure_per_item_histogram),
                ]
            )
            writerk.writerow(
                [
                    users_stem,
                    rule,
                    len(least_pop),
                    backbone_path.name,
                    metricsk.exposure_topk_count,
                    f"{metricsk.exposure_topk_ratio:.6f}",
                    metricsk.exposure_topk_upper_bound_count,
                    f"{metricsk.exposure_topk_upper_bound_ratio:.6f}",
                    metricsk.items_with_exposure,
                    metricsk.items_without_exposure,
                    histogram_to_string(metricsk.exposure_per_item_histogram),
                ]
            )

    print(f"Saved least-popular exposure top20 metrics to: {out_top20_path}")
    print(f"Saved least-popular exposure top{args.topk} metrics to: {out_topk_path}")


if __name__ == "__main__":
    main()
