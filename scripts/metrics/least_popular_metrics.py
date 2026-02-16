"""
Compute metrics for least-popular items per method using item-popularity mapping.

For each method (ItemKNN, UserKNN, BPRMF, MultiVAE) compute two scenarios:
  1) N=300 from MALMR quartiles file:
     - select 300 least-popular items among items in MALMR quartiles file
     - evaluate on recommendations, baselines, and MALMR quartiles file
     - restrict to users in MALMR quartiles file
  2) N=100 from MALMR least-popular users file:
     - select 100 least-popular items among items in MALMR least-popular users file
     - evaluate on recommendations, baselines, and MALMR least-popular users file
     - restrict to users in MALMR least-popular users file

Outputs (one pair per method):
  - data/metrics/least_popular_hitratio_top10_<method>.tsv
  - data/metrics/least_popular_avg_position_<method>.tsv
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DATA_PROCESSED = Path("data/processed")
DATA_RECOMMENDATIONS = Path("data/recommendations")
DATA_RERANKED = Path("data/reranked")
DATA_BASELINES = Path("data/reranking_baselines")
DATA_METRICS = Path("data/metrics")

ITEM_COUNT_MAPPING = DATA_PROCESSED / "item_count_mapping.json"

SCENARIOS = [
    ("quartiles", 30),
    ("least_pop", 8),
]

INPUT_METHOD_FILES = {
    "itemknn": DATA_RECOMMENDATIONS / "ItemKNN.tsv",
    "userknn": DATA_RECOMMENDATIONS / "UserKNN.tsv",
    "bprmfbatch": DATA_RECOMMENDATIONS / "BPRMFBatch.tsv",
    "multivae": DATA_RECOMMENDATIONS / "MultiVAE.tsv",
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
    ],
    "bprmfbatch": [],
    "multivae": [],
}


@dataclass
class HitMetrics:
    hit_top10_count: int
    total_top10_slots: int
    hit_top10_ratio: float


@dataclass
class AvgPosMetrics:
    least_pop_count: int
    avg_position: float | None


def load_item_counts(path: Path) -> Dict[str, int]:
    if not path.exists():
        raise FileNotFoundError(f"Missing item_count_mapping: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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
                item = header[item_idx] if len(header) > 1 else ""
                score = float(header[score_idx]) if score_idx is not None and len(header) > 2 else 0.0
                if users_filter is None or user in users_filter:
                    rankings.setdefault(user, []).append((item, score))
        for row in reader:
            if not row:
                continue
            user = row[uid_idx]
            item = row[item_idx] if len(row) > item_idx else ""
            score = float(row[score_idx]) if score_idx is not None and len(row) > score_idx else 0.0
            if users_filter is None or user in users_filter:
                rankings.setdefault(user, []).append((item, score))
    return rankings


def order_rankings(ranking: Dict[str, List[Tuple[str, float]]], *, score_desc: bool) -> Dict[str, List[str]]:
    ordered: Dict[str, List[str]] = {}
    for user, items in ranking.items():
        if score_desc:
            items_sorted = sorted(items, key=lambda x: x[1], reverse=True)
        else:
            items_sorted = items
        ordered[user] = [item for item, _ in items_sorted]
    return ordered


def compute_hitratio_top10(ordered: Dict[str, List[str]], least_pop: set[str]) -> HitMetrics:
    hit_top10 = 0
    total_top10 = 0
    for _, items in ordered.items():
        top10 = items[:10]
        total_top10 += len(top10)
        hit_top10 += sum(1 for it in top10 if it in least_pop)
    ratio = (hit_top10 / total_top10) if total_top10 > 0 else 0.0
    return HitMetrics(hit_top10, total_top10, ratio)


def compute_avg_position_top20(ordered: Dict[str, List[str]], least_pop: set[str]) -> AvgPosMetrics:
    positions: List[int] = []
    for _, items in ordered.items():
        for idx, it in enumerate(items[:20], start=1):
            if it in least_pop:
                positions.append(idx)
    least_pop_count = len(positions)
    avg_pos = (sum(positions) / least_pop_count) if least_pop_count > 0 else None
    return AvgPosMetrics(least_pop_count, avg_pos)


def least_popular_from_method_items(method_items: set[str], item_counts: Dict[str, int], n: int) -> set[str]:
    candidates = [(item_counts[i], i) for i in method_items if i in item_counts]
    # sort by count asc, then item_id for determinism
    candidates.sort(key=lambda x: (x[0], x[1]))
    return {item_id for _, item_id in candidates[:n]}


def iter_items_in_method_file(path: Path) -> set[str]:
    items = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            items.add(parts[1])
    return items


def load_users_from_malmr_quartiles(path: Path) -> set[str]:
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
            if not row:
                continue
            users.add(row[uid_idx])
    return users


def load_users_from_malmr_least_pop(path: Path) -> set[str]:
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
            if not row:
                continue
            users.add(row[uid_idx])
    return users


def main() -> None:
    DATA_METRICS.mkdir(parents=True, exist_ok=True)
    item_counts = load_item_counts(ITEM_COUNT_MAPPING)

    for method, method_path in INPUT_METHOD_FILES.items():
        if not method_path.exists():
            print(f"⚠️ Missing method file: {method_path}")
            continue

        hit_out = DATA_METRICS / f"least_popular_hitratio_top10_{method}.tsv"
        avg_out = DATA_METRICS / f"least_popular_avg_position_{method}.tsv"

        with hit_out.open("w", encoding="utf-8", newline="") as hit_f, \
             avg_out.open("w", encoding="utf-8", newline="") as avg_f:
            hit_writer = csv.writer(hit_f, delimiter="\t")
            avg_writer = csv.writer(avg_f, delimiter="\t")

            hit_writer.writerow(["scenario", "least_popular_items", "file", "hit_top10_count", "hit_top10_ratio"])
            avg_writer.writerow(["scenario", "least_popular_items", "file", "least_pop_count", "avg_position"])

            for scenario, n in SCENARIOS:
                if scenario == "quartiles":
                    ref_path = DATA_RERANKED / f"MALMR_{method}_user_quartiles_sampled.tsv"
                    users_filter = load_users_from_malmr_quartiles(ref_path) if ref_path.exists() else set()
                else:
                    ref_path = DATA_RERANKED / f"MALMR_{method}_users_for_least_popular_items_n500.tsv"
                    users_filter = load_users_from_malmr_least_pop(ref_path) if ref_path.exists() else set()

                if not ref_path.exists():
                    print(f"⚠️ Missing MALMR file: {ref_path} (skipping {scenario})")
                    continue
                if not users_filter:
                    print(f"⚠️ No users found in: {ref_path} (skipping {scenario})")
                    continue

                # Define least-popular items based on items present in the reference MALMR file
                method_items = iter_items_in_method_file(ref_path)
                if not method_items:
                    print(f"⚠️ No items found in: {ref_path} (skipping {scenario})")
                    continue

                least_pop = least_popular_from_method_items(method_items, item_counts, n)

                # Evaluate original recommendations (restricted to reference users)
                rankings = load_rankings(method_path, users_filter=users_filter)
                ordered = order_rankings(rankings, score_desc=True)
                hit = compute_hitratio_top10(ordered, least_pop)
                avg = compute_avg_position_top20(ordered, least_pop)
                hit_writer.writerow([scenario, n, method_path.name, hit.hit_top10_count, f"{hit.hit_top10_ratio:.6f}"])
                avg_writer.writerow([scenario, n, method_path.name, avg.least_pop_count, f"{avg.avg_position:.6f}" if avg.avg_position is not None else "NA"])

                # Evaluate reference MALMR file itself
                rankings = load_rankings(ref_path, users_filter=users_filter)
                ordered = order_rankings(rankings, score_desc=True)
                hit = compute_hitratio_top10(ordered, least_pop)
                avg = compute_avg_position_top20(ordered, least_pop)
                hit_writer.writerow([scenario, n, ref_path.name, hit.hit_top10_count, f"{hit.hit_top10_ratio:.6f}"])
                avg_writer.writerow([scenario, n, ref_path.name, avg.least_pop_count, f"{avg.avg_position:.6f}" if avg.avg_position is not None else "NA"])

                # Evaluate baselines (restricted to reference users)
                for bpath in BASELINES_BY_METHOD.get(method, []):
                    if not bpath.exists():
                        continue
                    rankings = load_rankings(bpath, users_filter=users_filter)
                    ordered = order_rankings(rankings, score_desc=True)
                    hit = compute_hitratio_top10(ordered, least_pop)
                    avg = compute_avg_position_top20(ordered, least_pop)
                    hit_writer.writerow([scenario, n, bpath.name, hit.hit_top10_count, f"{hit.hit_top10_ratio:.6f}"])
                    avg_writer.writerow([scenario, n, bpath.name, avg.least_pop_count, f"{avg.avg_position:.6f}" if avg.avg_position is not None else "NA"])

        print(f"✅ Saved hitratio metrics to: {hit_out}")
        print(f"✅ Saved avg position metrics to: {avg_out}")


if __name__ == "__main__":
    main()
