"""
Compute metrics for least-popular items per method using item-popularity mapping.

For each method (ItemKNN, UserKNN, BPRMF, MultiVAE) compute two scenarios:
  1) quartiles scenario (N=30):
     - select 30 least-popular items among items in MALMR quartiles file
     - evaluate on recommendations, baselines, and MALMR quartiles file
     - restrict to users in MALMR quartiles file
  2) least_pop scenario (N=8):
     - select 8 least-popular items among items in MALMR least-pop users file
     - evaluate on recommendations, baselines, and MALMR least-popular users file
     - restrict to users in MALMR least-popular users file

Outputs (one set per selected method and, optionally, prompt):
  - data/metrics/least_popular_hitratio_top10_<method>[ _<prompt>].tsv
  - data/metrics/least_popular_hitratio_top5_<method>[ _<prompt>].tsv
  - data/metrics/least_popular_avg_position_<method>[ _<prompt>].tsv

Run:
  # without prompt suffix
  python3 scripts/metrics/least_popular_metrics.py --methods itemknn

  # with prompt suffix
  python3 scripts/metrics/least_popular_metrics.py --methods itemknn --prompts prompts_v2
  python3 scripts/metrics/least_popular_metrics.py --methods itemknn userknn --prompts prompts_v1 prompts_v2
"""

from __future__ import annotations

import argparse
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
PROMPT_VARIANTS = ["prompts_v1", "prompts_v2"]
DEFAULT_METHODS = ["itemknn", "userknn", "bprmfbatch", "multivae"]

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
    hit_topk_count: int
    total_topk_slots: int
    hit_topk_ratio: float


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


def compute_hitratio_topk(ordered: Dict[str, List[str]], least_pop: set[str], k: int) -> HitMetrics:
    hit_topk = 0
    total_topk = 0
    for _, items in ordered.items():
        topk = items[:k]
        total_topk += len(topk)
        hit_topk += sum(1 for it in topk if it in least_pop)
    ratio = (hit_topk / total_topk) if total_topk > 0 else 0.0
    return HitMetrics(hit_topk, total_topk, ratio)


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
    parser = argparse.ArgumentParser(description="Compute least-popular metrics for selected methods/prompts.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=DEFAULT_METHODS,
        required=True,
        help="Methods to evaluate (e.g. itemknn userknn).",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        choices=PROMPT_VARIANTS,
        default=None,
        help="Optional prompt variants (prompts_v1 and/or prompts_v2). If omitted, use files without prompt suffix.",
    )
    args = parser.parse_args()

    DATA_METRICS.mkdir(parents=True, exist_ok=True)
    item_counts = load_item_counts(ITEM_COUNT_MAPPING)

    for method in args.methods:
        method_path = INPUT_METHOD_FILES[method]
        if not method_path.exists():
            print(f"⚠️ Missing method file: {method_path}")
            continue

        prompt_values: list[str | None] = args.prompts if args.prompts else [None]
        for prompt in prompt_values:
            prompt_suffix = f"_{prompt}" if prompt else ""
            hit10_out = DATA_METRICS / f"least_popular_hitratio_top10_{method}{prompt_suffix}.tsv"
            hit5_out = DATA_METRICS / f"least_popular_hitratio_top5_{method}{prompt_suffix}.tsv"
            avg_out = DATA_METRICS / f"least_popular_avg_position_{method}{prompt_suffix}.tsv"

            with hit10_out.open("w", encoding="utf-8", newline="") as hit10_f, \
                 hit5_out.open("w", encoding="utf-8", newline="") as hit5_f, \
                 avg_out.open("w", encoding="utf-8", newline="") as avg_f:
                hit10_writer = csv.writer(hit10_f, delimiter="\t")
                hit5_writer = csv.writer(hit5_f, delimiter="\t")
                avg_writer = csv.writer(avg_f, delimiter="\t")

                hit10_writer.writerow(["scenario", "least_popular_items", "file", "hit_top10_count", "hit_top10_ratio"])
                hit5_writer.writerow(["scenario", "least_popular_items", "file", "hit_top5_count", "hit_top5_ratio"])
                avg_writer.writerow(["scenario", "least_popular_items", "file", "least_pop_count", "avg_position"])

                for scenario, n in SCENARIOS:
                    if scenario == "quartiles":
                        ref_path = DATA_RERANKED / f"MALMR_{method}_user_quartiles_sampled{prompt_suffix}.tsv"
                        users_filter = load_users_from_malmr_quartiles(ref_path) if ref_path.exists() else set()
                    else:
                        ref_path = DATA_RERANKED / f"MALMR_{method}_users_for_least_popular_items_n500{prompt_suffix}.tsv"
                        users_filter = load_users_from_malmr_least_pop(ref_path) if ref_path.exists() else set()

                    if not ref_path.exists():
                        print(f"⚠️ Missing MALMR file: {ref_path} (skipping {scenario}{prompt_suffix})")
                        continue
                    if not users_filter:
                        print(f"⚠️ No users found in: {ref_path} (skipping {scenario}{prompt_suffix})")
                        continue

                    # Define least-popular items based on items present in the reference MALMR file
                    method_items = iter_items_in_method_file(ref_path)
                    if not method_items:
                        print(f"⚠️ No items found in: {ref_path} (skipping {scenario}{prompt_suffix})")
                        continue

                    least_pop = least_popular_from_method_items(method_items, item_counts, n)

                    # Evaluate original recommendations (restricted to reference users)
                    rankings = load_rankings(method_path, users_filter=users_filter)
                    ordered = order_rankings(rankings, score_desc=True)
                    hit10 = compute_hitratio_topk(ordered, least_pop, 10)
                    hit5 = compute_hitratio_topk(ordered, least_pop, 5)
                    avg = compute_avg_position_top20(ordered, least_pop)
                    hit10_writer.writerow([scenario, n, method_path.name, hit10.hit_topk_count, f"{hit10.hit_topk_ratio:.6f}"])
                    hit5_writer.writerow([scenario, n, method_path.name, hit5.hit_topk_count, f"{hit5.hit_topk_ratio:.6f}"])
                    avg_writer.writerow([scenario, n, method_path.name, avg.least_pop_count, f"{avg.avg_position:.6f}" if avg.avg_position is not None else "NA"])

                    # Evaluate reference MALMR file itself
                    rankings = load_rankings(ref_path, users_filter=users_filter)
                    ordered = order_rankings(rankings, score_desc=True)
                    hit10 = compute_hitratio_topk(ordered, least_pop, 10)
                    hit5 = compute_hitratio_topk(ordered, least_pop, 5)
                    avg = compute_avg_position_top20(ordered, least_pop)
                    hit10_writer.writerow([scenario, n, ref_path.name, hit10.hit_topk_count, f"{hit10.hit_topk_ratio:.6f}"])
                    hit5_writer.writerow([scenario, n, ref_path.name, hit5.hit_topk_count, f"{hit5.hit_topk_ratio:.6f}"])
                    avg_writer.writerow([scenario, n, ref_path.name, avg.least_pop_count, f"{avg.avg_position:.6f}" if avg.avg_position is not None else "NA"])

                    # Evaluate baselines (restricted to reference users)
                    for bpath in BASELINES_BY_METHOD.get(method, []):
                        if not bpath.exists():
                            continue
                        rankings = load_rankings(bpath, users_filter=users_filter)
                        ordered = order_rankings(rankings, score_desc=True)
                        hit10 = compute_hitratio_topk(ordered, least_pop, 10)
                        hit5 = compute_hitratio_topk(ordered, least_pop, 5)
                        avg = compute_avg_position_top20(ordered, least_pop)
                        hit10_writer.writerow([scenario, n, bpath.name, hit10.hit_topk_count, f"{hit10.hit_topk_ratio:.6f}"])
                        hit5_writer.writerow([scenario, n, bpath.name, hit5.hit_topk_count, f"{hit5.hit_topk_ratio:.6f}"])
                        avg_writer.writerow([scenario, n, bpath.name, avg.least_pop_count, f"{avg.avg_position:.6f}" if avg.avg_position is not None else "NA"])

            print(f"✅ Saved hitratio metrics to: {hit10_out}")
            print(f"✅ Saved hitratio metrics to: {hit5_out}")
            print(f"✅ Saved avg position metrics to: {avg_out}")


if __name__ == "__main__":
    main()
