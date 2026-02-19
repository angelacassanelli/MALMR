"""
Compute Kendall's W (concordance) across multiple rankings per user.

For each method, compares:
  - recommendations (original)
  - MALMR quartiles
  - all available baselines (4 for itemknn/userknn)

Runs two scenarios:
  - users from MALMR_<method>_user_quartiles_sampled.tsv
  - users from MALMR_<method>_users_for_least_popular_items_n500.tsv

Outputs:
  - data/metrics/kendall_w_<method>.tsv
  - data/metrics/kendall_w_<method>_summary.tsv
  - data/metrics/kendall_w_<method>_<prompt>.tsv
  - data/metrics/kendall_w_<method>_<prompt>_summary.tsv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

DATA_RECOMMENDATIONS = Path("data/recommendations")
DATA_RERANKED = Path("data/reranked")
DATA_BASELINES = Path("data/reranking_baselines")
DATA_METRICS = Path("data/metrics")

TOP_N = 20
PROMPT_VARIANTS = ["prompts_v1", "prompts_v2"]
DEFAULT_METHODS = ["itemknn", "userknn", "bprmfbatch", "multivae"]

METHOD_FILES = {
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

SCENARIOS = [
    ("quartiles", "MALMR_{method}_user_quartiles_sampled.tsv"),
    ("least_pop", "MALMR_{method}_users_for_least_popular_items_n500.tsv"),
]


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
            if not row:
                continue
            users.add(row[uid_idx])
    return users


def load_rankings(path: Path, users_filter: set[str]) -> Dict[str, List[Tuple[str, float]]]:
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
                if user in users_filter:
                    item = header[item_idx] if len(header) > 1 else ""
                    score = float(header[score_idx]) if score_idx is not None and len(header) > 2 else 0.0
                    rankings.setdefault(user, []).append((item, score))
        for row in reader:
            if not row:
                continue
            user = row[uid_idx]
            if user not in users_filter:
                continue
            item = row[item_idx] if len(row) > item_idx else ""
            score = float(row[score_idx]) if score_idx is not None and len(row) > score_idx else 0.0
            rankings.setdefault(user, []).append((item, score))
    return rankings


def order_rankings(ranking: Dict[str, List[Tuple[str, float]]]) -> Dict[str, List[str]]:
    ordered: Dict[str, List[str]] = {}
    for user, items in ranking.items():
        # If score provided, sort desc; otherwise keep input order
        if items and items[0][1] != 0.0:
            items_sorted = sorted(items, key=lambda x: x[1], reverse=True)
        else:
            items_sorted = items
        ordered[user] = [item for item, _ in items_sorted][:TOP_N]
    return ordered


def kendall_w(rankings: List[List[str]]) -> float | None:
    """Compute Kendall's W for multiple rankings over the same items."""
    if not rankings:
        return None
    m = len(rankings)
    n = len(rankings[0])
    if n < 2 or m < 2:
        return None

    # Build rank matrix: item -> rank for each ranking
    items = rankings[0]
    item_index = {item: i for i, item in enumerate(items)}
    # Sum ranks per item
    rank_sums = [0] * n
    for r in rankings:
        for rank_pos, item in enumerate(r, start=1):
            idx = item_index[item]
            rank_sums[idx] += rank_pos

    mean_r = m * (n + 1) / 2.0
    s = sum((ri - mean_r) ** 2 for ri in rank_sums)
    denom = m * m * (n ** 3 - n)
    if denom == 0:
        return None
    return 12 * s / denom


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Kendall's W for selected methods/prompts.")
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

    for method in args.methods:
        rec_path = METHOD_FILES[method]
        if not rec_path.exists():
            print(f"⚠️ Missing recommendations file for {method}: {rec_path}")
            continue

        prompt_values: list[str | None] = args.prompts if args.prompts else [None]
        for prompt in prompt_values:
            prompt_suffix = f"_{prompt}" if prompt else ""
            out_path = DATA_METRICS / f"kendall_w_{method}{prompt_suffix}.tsv"
            summary_path = DATA_METRICS / f"kendall_w_{method}{prompt_suffix}_summary.tsv"

            with out_path.open("w", encoding="utf-8", newline="") as out_f:
                writer = csv.writer(out_f, delimiter="\t")
                writer.writerow(["scenario", "user_id", "w", "n_items", "n_rankings"])

                summary_rows = []

                for scenario, pattern in SCENARIOS:
                    malmr_pattern = pattern.replace(".tsv", f"{prompt_suffix}.tsv")
                    malmr_path = DATA_RERANKED / malmr_pattern.format(method=method)
                    if not malmr_path.exists():
                        print(f"⚠️ Missing MALMR file for {method} ({scenario}{prompt_suffix}): {malmr_path}")
                        continue

                    users = load_users(malmr_path)
                    if not users:
                        print(f"⚠️ No users in {malmr_path}")
                        continue

                    # Load rankings for each source restricted to these users
                    rec_rank = order_rankings(load_rankings(rec_path, users))
                    malmr_rank = order_rankings(load_rankings(malmr_path, users))

                    baseline_paths = [p for p in BASELINES_BY_METHOD.get(method, []) if p.exists()]
                    baseline_ranks = [order_rankings(load_rankings(p, users)) for p in baseline_paths]

                    w_values = []
                    skipped = 0

                    for user in users:
                        lists = []
                        if user in rec_rank:
                            lists.append(rec_rank[user])
                        if user in malmr_rank:
                            lists.append(malmr_rank[user])
                        for br in baseline_ranks:
                            if user in br:
                                lists.append(br[user])

                        if len(lists) < 2:
                            skipped += 1
                            continue

                        # Ensure same items across all rankings
                        base_set = set(lists[0])
                        if any(set(lst) != base_set for lst in lists[1:]):
                            skipped += 1
                            continue

                        w = kendall_w(lists)
                        if w is None:
                            skipped += 1
                            continue
                        writer.writerow([scenario, user, f"{w:.6f}", len(lists[0]), len(lists)])
                        w_values.append(w)

                    avg_w = sum(w_values) / len(w_values) if w_values else None
                    summary_rows.append([scenario, len(users), len(w_values), skipped, f"{avg_w:.6f}" if avg_w is not None else "NA"])

            with summary_path.open("w", encoding="utf-8", newline="") as s_f:
                sw = csv.writer(s_f, delimiter="\t")
                sw.writerow(["scenario", "total_users", "users_with_w", "users_skipped", "avg_w"])
                for row in summary_rows:
                    sw.writerow(row)

            print(f"✅ Saved per-user W to: {out_path}")
            print(f"✅ Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()
