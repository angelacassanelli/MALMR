"""
Rebuild accuracy rankings from logged specialist outputs using the live accuracy merger.

Given one existing MALMR diversity TSV, this script:
1. infers the corresponding run log and base recommender file
2. extracts all successful wrapper outputs for each user
3. rebuilds the per-user merger payload in ASIN space
4. replays only the accuracy merger path
5. writes the replayed accuracy TSV plus a JSON dump of the extracted partial lists

Run:
  python3 scripts/metrics/replay_accuracy_from_log.py \
    --source-diversity-tsv data/reranked/MALMR_itemknn_..._diversity_20260508_230100.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.slm_reranker.tools import (  # noqa: E402
    HEURISTIC_WRAPPER_BY_VARIANT,
    build_accuracy_ranking_from_specialists,
    clear_current_item_id_mapping,
    set_current_item_id_mapping,
)
from scripts.slm_reranker.utils import build_local_item_id_maps, map_item_ids  # noqa: E402


DATA_RERANKED = ROOT_DIR / "data" / "reranked"
DATA_RECOMMENDATIONS = ROOT_DIR / "data" / "recommendations"
LOG_DIR = ROOT_DIR / "log"

WRAPPER_SUCCESS_RE = re.compile(
    r"WRAPPER_TOOL_SUCCESS user=(?P<user>\S+) wrapper=(?P<wrapper>\S+) items=(?P<count>\d+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay the accuracy merger from one MALMR run log.")
    parser.add_argument("--source-diversity-tsv", required=True, help="Existing MALMR diversity TSV for the target run.")
    parser.add_argument("--log-path", help="Override the inferred run log path.")
    parser.add_argument("--recommendation-path", help="Override the inferred base recommendation TSV.")
    parser.add_argument("--output-path", help="Where to write the replayed accuracy TSV.")
    parser.add_argument("--partials-path", help="Where to write the extracted per-user merger payload JSON.")
    return parser.parse_args()


def resolve_existing_path(value: str | Path) -> Path:
    path = Path(value)
    if path.exists():
        return path
    raise FileNotFoundError(f"Missing file: {path}")


def infer_method(source_diversity_path: Path) -> str:
    name = source_diversity_path.name.lower()
    if "itemknn" in name:
        return "itemknn"
    if "userknn" in name:
        return "userknn"
    raise ValueError(f"Could not infer method from filename: {source_diversity_path.name}")


def infer_log_path(source_diversity_path: Path) -> Path:
    match = re.match(r"(?P<prefix>.+)_diversity_(?P<stamp>\d{8}_\d+)$", source_diversity_path.stem)
    if not match:
        raise ValueError(f"Could not infer log path from filename: {source_diversity_path.name}")
    log_name = f"{match.group('prefix')}_{match.group('stamp')}.log"
    return LOG_DIR / log_name


def infer_output_path(source_diversity_path: Path) -> Path:
    match = re.match(r"(?P<prefix>.+)_diversity_(?P<stamp>\d{8}_\d+)$", source_diversity_path.stem)
    if not match:
        raise ValueError(f"Could not infer output path from filename: {source_diversity_path.name}")
    output_name = f"{match.group('prefix')}_accuracy_{match.group('stamp')}_replay_newmerger.tsv"
    return DATA_RERANKED / output_name


def infer_partials_path(output_path: Path) -> Path:
    return output_path.with_suffix(".partial_lists.json")


def recommendation_path_for_method(method: str) -> Path:
    if method == "itemknn":
        return DATA_RECOMMENDATIONS / "ItemKNN_200.tsv"
    if method == "userknn":
        return DATA_RECOMMENDATIONS / "UserKNN_200.tsv"
    raise ValueError(f"Unsupported method: {method}")


def load_users_in_order(path: Path) -> list[str]:
    users = []
    seen = set()
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header and "user_id" in header:
            user_idx = header.index("user_id")
        else:
            user_idx = 0
            if header and header[0] != "0":
                user = header[user_idx]
                if user not in seen:
                    users.append(user)
                    seen.add(user)
        for row in reader:
            if not row:
                continue
            user = row[user_idx]
            if user not in seen:
                users.append(user)
                seen.add(user)
    return users


def load_base_recommendations(path: Path, target_users: set[str], top_n: int = 100) -> dict[str, list[str]]:
    rows_by_user = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row_idx, row in enumerate(reader):
            if not row:
                continue
            if row_idx == 0 and row[:3] == ["0", "1", "2"]:
                continue
            if row[0] == "user_id":
                continue
            if len(row) < 2:
                continue
            user_id = row[0]
            if user_id not in target_users:
                continue
            item_id = row[1]
            try:
                score = float(row[2]) if len(row) > 2 else 0.0
            except ValueError:
                score = 0.0
            rows_by_user[user_id].append((score, row_idx, item_id))

    base_rankings = {}
    for user_id, entries in rows_by_user.items():
        entries.sort(key=lambda entry: (-entry[0], entry[1]))
        deduped_items = []
        seen_items = set()
        for _, _, item_id in entries:
            if item_id in seen_items:
                continue
            deduped_items.append(item_id)
            seen_items.add(item_id)
            if len(deduped_items) >= top_n:
                break
        base_rankings[user_id] = deduped_items
    return base_rankings


def _extract_ranked_items_json(lines: list[str], start_index: int) -> tuple[list[str] | None, int]:
    buffer = []
    idx = start_index
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            if buffer:
                break
            continue
        buffer.append(line)
        joined = "\n".join(buffer)
        try:
            payload = json.loads(joined)
        except json.JSONDecodeError:
            idx += 1
            continue
        ranked_items = payload.get("ranked_items")
        if isinstance(ranked_items, list):
            return [str(item).strip() for item in ranked_items], idx
        return None, idx
    return None, idx


def extract_wrapper_outputs(log_path: Path, target_users: set[str]) -> dict[str, dict[str, list[str]]]:
    wrapper_outputs = defaultdict(dict)
    lines = log_path.read_text(encoding="utf-8").splitlines()
    idx = 0
    while idx < len(lines):
        match = WRAPPER_SUCCESS_RE.search(lines[idx])
        if not match:
            idx += 1
            continue

        user_id = match.group("user")
        wrapper_name = match.group("wrapper")
        if user_id not in target_users:
            idx += 1
            continue

        search_idx = idx + 1
        while search_idx < len(lines) and lines[search_idx].strip() != f"Name: {wrapper_name}":
            search_idx += 1
        if search_idx >= len(lines):
            idx += 1
            continue

        ranked_items, end_idx = _extract_ranked_items_json(lines, search_idx + 1)
        if ranked_items is not None:
            wrapper_outputs[user_id][wrapper_name] = ranked_items
        idx = max(end_idx + 1, idx + 1)
    return wrapper_outputs


def build_merger_payload_asins(
    recommendation_list: list[str],
    wrapper_outputs_local: dict[str, list[str]],
) -> dict:
    asin_to_local, local_to_asin = build_local_item_id_maps(recommendation_list)

    def map_local_list(items: list[str] | None) -> list[str] | None:
        if items is None:
            return None
        return [local_to_asin.get(str(item).strip(), str(item).strip()) for item in items]

    category_partial_lists = {}
    heuristic_wrappers = set(HEURISTIC_WRAPPER_BY_VARIANT.values())
    for wrapper_name, ranked_items in wrapper_outputs_local.items():
        if wrapper_name in heuristic_wrappers:
            continue
        category_partial_lists[wrapper_name] = map_local_list(ranked_items) or []

    return {
        "recommendation_list": list(recommendation_list),
        "category_partial_lists": category_partial_lists,
        "diversity_ranked_items": map_local_list(wrapper_outputs_local.get(HEURISTIC_WRAPPER_BY_VARIANT["diversity"])),
        "accuracy_ranked_items": map_local_list(wrapper_outputs_local.get(HEURISTIC_WRAPPER_BY_VARIANT["accuracy"])),
    }


def replay_accuracy_ranking(
    recommendation_list: list[str],
    wrapper_outputs_local: dict[str, list[str]],
) -> list[str]:
    asin_to_local, local_to_asin = build_local_item_id_maps(recommendation_list)
    local_recommendation_list = map_item_ids(recommendation_list, asin_to_local)
    category_partial_lists = {
        wrapper_name: list(ranked_items)
        for wrapper_name, ranked_items in wrapper_outputs_local.items()
        if wrapper_name not in HEURISTIC_WRAPPER_BY_VARIANT.values()
    }
    accuracy_ranked_items = wrapper_outputs_local.get(HEURISTIC_WRAPPER_BY_VARIANT["accuracy"])

    mapping_tokens = set_current_item_id_mapping(local_to_asin)
    try:
        merged_local_items = build_accuracy_ranking_from_specialists(
            local_recommendation_list,
            category_partial_lists,
            accuracy_ranked_items=accuracy_ranked_items,
        )
    finally:
        clear_current_item_id_mapping(mapping_tokens)

    return [local_to_asin[item_id] for item_id in merged_local_items]


def write_reranked_tsv(path: Path, rankings_by_user: dict[str, list[str]], user_order: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["user_id", "item_id", "rank"])
        for user_id in user_order:
            ranked_items = rankings_by_user.get(user_id, [])
            total_items = len(ranked_items)
            for idx, item_id in enumerate(ranked_items):
                writer.writerow([user_id, item_id, total_items - idx])


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)


def main() -> None:
    args = parse_args()
    source_diversity_path = resolve_existing_path(args.source_diversity_tsv)
    method = infer_method(source_diversity_path)
    log_path = resolve_existing_path(args.log_path) if args.log_path else resolve_existing_path(infer_log_path(source_diversity_path))
    recommendation_path = (
        resolve_existing_path(args.recommendation_path)
        if args.recommendation_path
        else resolve_existing_path(recommendation_path_for_method(method))
    )
    output_path = Path(args.output_path) if args.output_path else infer_output_path(source_diversity_path)
    partials_path = Path(args.partials_path) if args.partials_path else infer_partials_path(output_path)

    user_order = load_users_in_order(source_diversity_path)
    target_users = set(user_order)
    base_recommendations = load_base_recommendations(recommendation_path, target_users)
    wrapper_outputs_by_user = extract_wrapper_outputs(log_path, target_users)

    replayed_rankings = {}
    extracted_payloads = {}

    for user_id in user_order:
        recommendation_list = base_recommendations.get(user_id)
        if not recommendation_list:
            raise KeyError(f"Missing base recommendation list for user {user_id}")

        wrapper_outputs_local = wrapper_outputs_by_user.get(user_id, {})
        extracted_payloads[user_id] = build_merger_payload_asins(recommendation_list, wrapper_outputs_local)
        replayed_rankings[user_id] = replay_accuracy_ranking(recommendation_list, wrapper_outputs_local)

    write_reranked_tsv(output_path, replayed_rankings, user_order)
    write_json(partials_path, extracted_payloads)

    print(f"source_diversity_tsv\t{source_diversity_path}")
    print(f"log_path\t{log_path}")
    print(f"recommendation_path\t{recommendation_path}")
    print(f"users\t{len(user_order)}")
    print(f"output_path\t{output_path}")
    print(f"partials_path\t{partials_path}")


if __name__ == "__main__":
    main()
