"""
Compute Kendall's tau per user for pairwise comparisons:
  - recommendations vs MALMR
  - recommendations vs each baseline

Scenarios:
  - quartiles users (MALMR_<method>_user_quartiles_sampled.tsv)
  - least_pop users (MALMR_<method>_users_for_least_popular_items_n500.tsv)

Outputs:
  - data/metrics/kendall_tau_<method>.tsv (per-user)
  - data/metrics/kendall_tau_<method>_summary.tsv (summary per comparison)
  - data/metrics/kendall_tau_<method>_<prompt>.tsv (per-user)
  - data/metrics/kendall_tau_<method>_<prompt>_summary.tsv (summary per comparison)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, median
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
        if items and items[0][1] != 0.0:
            items_sorted = sorted(items, key=lambda x: x[1], reverse=True)
        else:
            items_sorted = items
        ordered[user] = [item for item, _ in items_sorted][:TOP_N]
    return ordered


def kendall_tau(a: List[str], b: List[str]) -> float | None:
    if len(a) != len(b) or len(a) < 2:
        return None
    if set(a) != set(b):
        return None
    n = len(a)
    rank_a = {item: i for i, item in enumerate(a)}
    rank_b = {item: i for i, item in enumerate(b)}
    concordant = 0
    discordant = 0
    items = a
    for i in range(n):
        for j in range(i + 1, n):
            ia, ja = rank_a[items[i]], rank_a[items[j]]
            ib, jb = rank_b[items[i]], rank_b[items[j]]
            if (ia - ja) * (ib - jb) > 0:
                concordant += 1
            elif (ia - ja) * (ib - jb) < 0:
                discordant += 1
    denom = n * (n - 1) / 2
    if denom == 0:
        return None
    return (concordant - discordant) / denom


def write_summary(summary_path: Path, rows: List[Tuple[str, str, int, int, int, float | None]]):
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["scenario", "comparison", "total_users", "users_with_tau", "users_skipped", "avg_tau", "median_tau"])
        for scenario, comp, total, with_tau, skipped, avg, med in rows:
            w.writerow([
                scenario,
                comp,
                total,
                with_tau,
                skipped,
                f"{avg:.6f}" if avg is not None else "NA",
                f"{med:.6f}" if med is not None else "NA",
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Kendall's tau for selected methods/prompts.")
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
            out_path = DATA_METRICS / f"kendall_tau_{method}{prompt_suffix}.tsv"
            summary_path = DATA_METRICS / f"kendall_tau_{method}{prompt_suffix}_summary.tsv"
            summary_rows = []

            with out_path.open("w", encoding="utf-8", newline="") as out_f:
                writer = csv.writer(out_f, delimiter="\t")
                writer.writerow(["scenario", "user_id", "comparison", "tau", "n_items"])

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

                    rec_rank = order_rankings(load_rankings(rec_path, users))
                    malmr_rank = order_rankings(load_rankings(malmr_path, users))

                    baseline_paths = [p for p in BASELINES_BY_METHOD.get(method, []) if p.exists()]
                    baseline_ranks = {p.name: order_rankings(load_rankings(p, users)) for p in baseline_paths}

                    comparisons = [("rec_vs_malmr", malmr_rank)]
                    for name, br in baseline_ranks.items():
                        comparisons.append((f"rec_vs_{name}", br))

                    for comp_name, comp_rank in comparisons:
                        tau_values = []
                        skipped = 0
                        for user in users:
                            if user not in rec_rank or user not in comp_rank:
                                skipped += 1
                                continue
                            a = rec_rank[user]
                            b = comp_rank[user]
                            tau = kendall_tau(a, b)
                            if tau is None:
                                skipped += 1
                                continue
                            writer.writerow([scenario, user, comp_name, f"{tau:.6f}", len(a)])
                            tau_values.append(tau)

                        total = len(users)
                        with_tau = len(tau_values)
                        avg_t = mean(tau_values) if tau_values else None
                        med_t = median(tau_values) if tau_values else None
                        summary_rows.append((scenario, comp_name, total, with_tau, skipped, avg_t, med_t))

            write_summary(summary_path, summary_rows)
            print(f"✅ Saved per-user tau to: {out_path}")
            print(f"✅ Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()
