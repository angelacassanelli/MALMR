"""
Compute average position of least-popular items for one method and one users-file cohort.

Input MALMR file is built from CLI args as:
  data/reranked/MALMR_<method>_<users_file>[ _<prompt>].tsv

Outputs:
  - data/metrics/avg_position/least_popular_avg_position_<method>_<users_file>[ _<prompt>].tsv

Run:
  python3 scripts/metrics/least_popular_avg_position.py \
    --method itemknn \
    --users-file user_quartiles_sampled \
    --n-least-popular 30

  python3 scripts/metrics/least_popular_avg_position.py \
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
DATA_METRICS = Path("data/metrics/avg_position")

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
class AvgPosMetrics:
    least_pop_count: int
    avg_position: float | None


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


def compute_avg_position_top20(ordered: Dict[str, List[str]], least_pop: set[str]) -> AvgPosMetrics:
    positions: List[int] = []
    for items in ordered.values():
        for idx, it in enumerate(items[:20], start=1):
            if it in least_pop:
                positions.append(idx)
    count = len(positions)
    avg_pos = (sum(positions) / count) if count else None
    return AvgPosMetrics(count, avg_pos)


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
    parser = argparse.ArgumentParser(description="Compute least-popular avg-position metrics.")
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
    avg_out = DATA_METRICS / f"least_popular_avg_position_{method}_{users_stem}{prompt_suffix}.tsv"

    if not ref_path.exists():
        raise FileNotFoundError(f"Missing MALMR reference file: {ref_path}")
    if not method_path.exists():
        raise FileNotFoundError(f"Missing method file: {method_path}")

    DATA_METRICS.mkdir(parents=True, exist_ok=True)
    users_filter = load_users(users_file_path)
    if not users_filter:
        raise ValueError(f"No users found in users file: {users_file_path}")

    item_counts = load_item_counts(ITEM_COUNT_MAPPING)
    method_items = iter_items_in_file(ref_path)
    if not method_items:
        raise ValueError(f"No items found in reference file: {ref_path}")
    least_pop = least_popular_from_method_items(method_items, item_counts, n)

    with avg_out.open("w", encoding="utf-8", newline="") as avg_f:
        w = csv.writer(avg_f, delimiter="\t")
        w.writerow(["users_file", "least_popular_items", "file", "least_pop_count", "avg_position"])

        rec_ordered = order_rankings(load_rankings(method_path, users_filter=users_filter))
        rec_avg = compute_avg_position_top20(rec_ordered, least_pop)
        w.writerow([users_stem, n, method_path.name, rec_avg.least_pop_count, f"{rec_avg.avg_position:.6f}" if rec_avg.avg_position is not None else "NA"])

        malmr_ordered = order_rankings(load_rankings(ref_path, users_filter=users_filter))
        malmr_avg = compute_avg_position_top20(malmr_ordered, least_pop)
        w.writerow([users_stem, n, ref_path.name, malmr_avg.least_pop_count, f"{malmr_avg.avg_position:.6f}" if malmr_avg.avg_position is not None else "NA"])

        for bpath in BASELINES_BY_METHOD.get(method, []):
            if not bpath.exists():
                continue
            b_ordered = order_rankings(load_rankings(bpath, users_filter=users_filter))
            b_avg = compute_avg_position_top20(b_ordered, least_pop)
            w.writerow([users_stem, n, bpath.name, b_avg.least_pop_count, f"{b_avg.avg_position:.6f}" if b_avg.avg_position is not None else "NA"])

    print(f"✅ Saved avg position metrics to: {avg_out}")


if __name__ == "__main__":
    main()
