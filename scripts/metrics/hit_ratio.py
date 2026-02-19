"""
Compute hit-ratio metrics for least-popular items for one method and one users-file cohort.

Input MALMR file is built from CLI args as:
  data/reranked/MALMR_<method>_<users_file>[ _<prompt>].tsv

Outputs:
  - data/metrics/hit_ratio/top10/least_popular_hitratio_top10_<method>_<users_file>[ _<prompt>].tsv
  - data/metrics/hit_ratio/top5/least_popular_hitratio_top5_<method>_<users_file>[ _<prompt>].tsv

Run:
  python3 scripts/metrics/hit_ratio.py \
    --method itemknn \
    --users-file user_quartiles_sampled \
    --n-least-popular 30

  python3 scripts/metrics/hit_ratio.py \
    --method itemknn \
    --users-file user_quartiles_sampled \
    --prompt prompts_v2 \
    --n-least-popular 30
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
DATA_METRICS = Path("data/metrics/hit_ratio")
DATA_METRICS_TOP10 = DATA_METRICS / "top10"
DATA_METRICS_TOP5 = DATA_METRICS / "top5"

ITEM_COUNT_MAPPING = DATA_PROCESSED / "item_count_mapping.json"
PROMPT_VARIANTS = ["prompts_v1", "prompts_v2"]
METHODS = ["itemknn", "userknn", "bprmf", "multivae"]

INPUT_METHOD_FILES = {
    "itemknn": DATA_RECOMMENDATIONS / "ItemKNN.tsv",
    "userknn": DATA_RECOMMENDATIONS / "UserKNN.tsv",
    "bprmf": DATA_RECOMMENDATIONS / "BPRMFBatch.tsv",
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
    "bprmf": [],
    "multivae": [],
}


@dataclass
class HitMetrics:
    hit_topk_count: int
    total_topk_slots: int
    hit_topk_ratio: float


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


def compute_hitratio_topk(ordered: Dict[str, List[str]], least_pop: set[str], k: int) -> HitMetrics:
    hit_topk = 0
    total_topk = 0
    for items in ordered.values():
        topk = items[:k]
        total_topk += len(topk)
        hit_topk += sum(1 for it in topk if it in least_pop)
    ratio = (hit_topk / total_topk) if total_topk > 0 else 0.0
    return HitMetrics(hit_topk, total_topk, ratio)


def least_popular_from_method_items(method_items: set[str], item_counts: Dict[str, int], n: int) -> set[str]:
    candidates = [(item_counts[i], i) for i in method_items if i in item_counts]
    candidates.sort(key=lambda x: (x[0], x[1]))
    return {item_id for _, item_id in candidates[:n]}


def iter_items_in_file(path: Path) -> set[str]:
    items = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] != "item_id":
                items.add(parts[1])
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute least-popular hit ratio metrics.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--users-file", required=True, help="Users cohort stem/path (e.g. user_quartiles_sampled).")
    parser.add_argument("--prompt", choices=PROMPT_VARIANTS, default=None)
    parser.add_argument(
        "--n-least-popular",
        type=int,
        required=True,
        help="Number of least-popular items to use for metric computation.",
    )
    args = parser.parse_args()

    method = args.method
    users_stem = normalize_users_file_stem(args.users_file)
    users_file_path = resolve_users_file_path(args.users_file)
    prompt_suffix = f"_{args.prompt}" if args.prompt else ""
    n = args.n_least_popular
    if n <= 0:
        raise ValueError("--n-least-popular must be > 0")

    ref_path = DATA_RERANKED / f"MALMR_{method}_{users_stem}{prompt_suffix}.tsv"
    method_path = INPUT_METHOD_FILES[method]
    hit10_out = DATA_METRICS_TOP10 / f"least_popular_hitratio_top10_{method}_{users_stem}{prompt_suffix}.tsv"
    hit5_out = DATA_METRICS_TOP5 / f"least_popular_hitratio_top5_{method}_{users_stem}{prompt_suffix}.tsv"

    if not ref_path.exists():
        raise FileNotFoundError(f"Missing MALMR reference file: {ref_path}")
    if not method_path.exists():
        raise FileNotFoundError(f"Missing method file: {method_path}")

    DATA_METRICS_TOP10.mkdir(parents=True, exist_ok=True)
    DATA_METRICS_TOP5.mkdir(parents=True, exist_ok=True)
    users_filter = load_users(users_file_path)
    if not users_filter:
        raise ValueError(f"No users found in users file: {users_file_path}")

    item_counts = load_item_counts(ITEM_COUNT_MAPPING)
    method_items = iter_items_in_file(ref_path)
    if not method_items:
        raise ValueError(f"No items found in reference file: {ref_path}")
    least_pop = least_popular_from_method_items(method_items, item_counts, n)

    with hit10_out.open("w", encoding="utf-8", newline="") as h10f, hit5_out.open("w", encoding="utf-8", newline="") as h5f:
        w10 = csv.writer(h10f, delimiter="\t")
        w5 = csv.writer(h5f, delimiter="\t")
        w10.writerow(["users_file", "least_popular_items", "file", "hit_top10_count", "hit_top10_ratio"])
        w5.writerow(["users_file", "least_popular_items", "file", "hit_top5_count", "hit_top5_ratio"])

        rec_ordered = order_rankings(load_rankings(method_path, users_filter=users_filter))
        rec10 = compute_hitratio_topk(rec_ordered, least_pop, 10)
        rec5 = compute_hitratio_topk(rec_ordered, least_pop, 5)
        w10.writerow([users_stem, n, method_path.name, rec10.hit_topk_count, f"{rec10.hit_topk_ratio:.6f}"])
        w5.writerow([users_stem, n, method_path.name, rec5.hit_topk_count, f"{rec5.hit_topk_ratio:.6f}"])

        malmr_ordered = order_rankings(load_rankings(ref_path, users_filter=users_filter))
        mal10 = compute_hitratio_topk(malmr_ordered, least_pop, 10)
        mal5 = compute_hitratio_topk(malmr_ordered, least_pop, 5)
        w10.writerow([users_stem, n, ref_path.name, mal10.hit_topk_count, f"{mal10.hit_topk_ratio:.6f}"])
        w5.writerow([users_stem, n, ref_path.name, mal5.hit_topk_count, f"{mal5.hit_topk_ratio:.6f}"])

        for bpath in BASELINES_BY_METHOD.get(method, []):
            if not bpath.exists():
                continue
            b_ordered = order_rankings(load_rankings(bpath, users_filter=users_filter))
            b10 = compute_hitratio_topk(b_ordered, least_pop, 10)
            b5 = compute_hitratio_topk(b_ordered, least_pop, 5)
            w10.writerow([users_stem, n, bpath.name, b10.hit_topk_count, f"{b10.hit_topk_ratio:.6f}"])
            w5.writerow([users_stem, n, bpath.name, b5.hit_topk_count, f"{b5.hit_topk_ratio:.6f}"])

    print(f"✅ Saved hitratio metrics to: {hit10_out}")
    print(f"✅ Saved hitratio metrics to: {hit5_out}")


if __name__ == "__main__":
    main()
