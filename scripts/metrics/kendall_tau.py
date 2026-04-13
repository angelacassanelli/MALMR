"""
Compute Kendall's tau for one method and one users-file cohort.

Input MALMR file is resolved from CLI args as:
  data/reranked/MALMR_<method>_<users_file>[ _<prompt>][ _<run_suffix>].tsv

Compared sources:
  - recommendations file for method vs each MALMR output variant
  - recommendations file for method vs available baselines for method

Outputs:
  - data/metrics/kendall/tau/kendall_tau_<method>_<users_file>[ _<prompt>][ _<run_suffix>].tsv

Run:
  python3 scripts/metrics/kendall_tau.py \
    --method itemknn \
    --users-file user_quartiles_sampled

  python3 scripts/metrics/kendall_tau.py \
    --method itemknn \
    --users-file user_quartiles_sampled \
    --prompt prompts_v3
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Tuple

DATA_PROCESSED = Path("data/processed")
DATA_RECOMMENDATIONS = Path("data/recommendations")
DATA_RERANKED = Path("data/reranked")
DATA_BASELINES = Path("data/reranking_baselines")
DATA_METRICS = Path("data/metrics/kendall/tau")

TOP_N = 20
DEFAULT_PROMPT = "prompts_v3"
PROMPT_VARIANTS = ["prompts_v1", "prompts_v2", "prompts_v3"]
METHODS = ["itemknn", "userknn"]

METHOD_FILES = {
    "itemknn": DATA_RECOMMENDATIONS / "ItemKNN.tsv",
    "userknn": DATA_RECOMMENDATIONS / "UserKNN.tsv",    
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
        items_sorted = sorted(items, key=lambda x: x[1], reverse=True)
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

    for i in range(n):
        for j in range(i + 1, n):
            v = (rank_a[a[i]] - rank_a[a[j]]) * (rank_b[a[i]] - rank_b[a[j]])
            if v > 0:
                concordant += 1
            elif v < 0:
                discordant += 1

    denom = n * (n - 1) / 2
    if denom == 0:
        return None
    return (concordant - discordant) / denom


def write_summary(path: Path, rows: List[Tuple[str, str, int, int, int, float | None, float | None]]):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["users_file", "comparison", "total_users", "users_with_tau", "users_skipped", "avg_tau", "median_tau"])
        for users_file, comp, total, with_tau, skipped, avg, med in rows:
            w.writerow([
                users_file,
                comp,
                total,
                with_tau,
                skipped,
                f"{avg:.6f}" if avg is not None else "NA",
                f"{med:.6f}" if med is not None else "NA",
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Kendall's tau.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--users-file", required=True, help="Users cohort stem/path (e.g. user_quartiles_sampled).")
    parser.add_argument("--prompt", choices=PROMPT_VARIANTS, default=DEFAULT_PROMPT)
    args = parser.parse_args()

    method = args.method
    users_stem = normalize_users_file_stem(args.users_file)
    users_file_path = resolve_users_file_path(args.users_file)
    prompt_suffix = f"_{args.prompt}" if args.prompt else ""

    rec_path = METHOD_FILES[method]
    if not rec_path.exists():
        raise FileNotFoundError(f"Missing recommendations file: {rec_path}")
    DATA_METRICS.mkdir(parents=True, exist_ok=True)

    users = load_users(users_file_path)
    if not users:
        raise ValueError(f"No users found in users file: {users_file_path}")

    rec_rank = order_rankings(load_rankings(rec_path, users))
    baseline_paths = [p for p in BASELINES_BY_METHOD.get(method, []) if p.exists()]
    baseline_ranks = {p.name: order_rankings(load_rankings(p, users)) for p in baseline_paths}
    for malmr_path, malmr_variant_suffix in resolve_malmr_paths(method, users_stem, args.prompt):
        out_path = DATA_METRICS / f"kendall_tau_{method}_{users_stem}{prompt_suffix}{malmr_variant_suffix}.tsv"
        malmr_rank = order_rankings(load_rankings(malmr_path, users))

        comparisons = [("rec_vs_malmr", malmr_rank)]
        for name, br in baseline_ranks.items():
            comparisons.append((f"rec_vs_{name}", br))

        summary_rows: List[Tuple[str, str, int, int, int, float | None, float | None]] = []

        for comp_name, comp_rank in comparisons:
            tau_values = []
            skipped = 0
            for user in users:
                if user not in rec_rank or user not in comp_rank:
                    skipped += 1
                    continue
                tau = kendall_tau(rec_rank[user], comp_rank[user])
                if tau is None:
                    skipped += 1
                    continue
                tau_values.append(tau)

            total = len(users)
            with_tau = len(tau_values)
            avg_t = mean(tau_values) if tau_values else None
            med_t = median(tau_values) if tau_values else None
            summary_rows.append((users_stem, comp_name, total, with_tau, skipped, avg_t, med_t))

        write_summary(out_path, summary_rows)
        print(f"✅ Saved tau summary to: {out_path}")


if __name__ == "__main__":
    main()
