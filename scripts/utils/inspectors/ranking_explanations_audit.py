import argparse
import json
import random
import re
from pathlib import Path


PROMPT_TEMPLATE = """You are an evaluator. Your task is to judge whether each ranking explanation is coherent with:
1) the user profile, and
2) the item metadata provided.

For each agent and item, assign:
- "coherent" if the explanation matches the item metadata and/or the user profile
- "uncertain" if there is not enough evidence to verify
- "not_coherent" if it contradicts the item metadata or the user profile

Then provide a final_assessment for the user (coherent/uncertain/not_coherent) based on the overall consistency.

User profile:
{user_profile}

Item metadata:
{item_metadata}

Ranking explanations:
{ranking_explanations}

Return JSON only with fields:
{{
  "user_id": "{user_id}",
  "analysis": {{
    "agent_name": {{
      "item_id": {{
        "assessment": "coherent|uncertain|not_coherent",
        "reason": ["..."]
      }}
    }}
  }},
  "final_assessment": "coherent|uncertain|not_coherent",
  "final_reason": "..."
}}
"""


def load_user_profiles(path: Path):
    users = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            uid = obj.get("user_id")
            if uid:
                users[uid] = obj
    return users


def load_item_metadata(path: Path):
    items = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            item_id = obj.get("item_id")
            if item_id:
                items[item_id] = obj
    return items


def parse_log_explanations(log_path: Path):
    """
    Parse tool outputs and associate ranking_explanations with the latest user_id seen.
    Returns: dict user_id -> dict agent -> explanations
    """
    user_map = {}
    current_user = None
    current_agent = None
    capturing = False
    buf = []
    brace_count = 0

    user_id_re = re.compile(r"user_id[:\"]\s*([A-Z0-9]+)")
    agent_re = re.compile(r"^Name:\s+(.+_agent_wrapper)\s*$")

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line_stripped = line.rstrip("\n")

            m = user_id_re.search(line_stripped)
            if m:
                current_user = m.group(1)

            m = agent_re.match(line_stripped)
            if m:
                current_agent = m.group(1)

            if not capturing and line_stripped.lstrip().startswith("{"):
                capturing = True
                buf = [line_stripped]
                brace_count = line_stripped.count("{") - line_stripped.count("}")
                if brace_count == 0:
                    capturing = False
                    obj_text = "\n".join(buf)
                    _maybe_store(obj_text, current_user, current_agent, user_map)
                continue

            if capturing:
                buf.append(line_stripped)
                brace_count += line_stripped.count("{") - line_stripped.count("}")
                if brace_count == 0:
                    capturing = False
                    obj_text = "\n".join(buf)
                    _maybe_store(obj_text, current_user, current_agent, user_map)

    return user_map


def _maybe_store(obj_text, user_id, agent, user_map):
    try:
        obj = json.loads(obj_text)
    except Exception:
        return
    if "ranking_explanations" in obj and user_id and agent:
        user_map.setdefault(user_id, {})
        user_map[user_id][agent] = obj["ranking_explanations"]


def main():
    parser = argparse.ArgumentParser(description="Build prompts to audit ranking explanations.")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--n-users", type=int, default=1)
    parser.add_argument("--users", type=Path, default=Path("data/processed/user_profiles.jsonl"))
    parser.add_argument("--items", type=Path, default=Path("data/processed/item_metadata.jsonl"))
    args = parser.parse_args()

    user_profiles = load_user_profiles(args.users)
    item_metadata = load_item_metadata(args.items)
    user_map = parse_log_explanations(args.log)

    if not user_map:
        print("No ranking_explanations found in log.")
        return

    all_users = list(user_map.keys())
    if args.n_users >= len(all_users):
        selected_users = all_users
    else:
        selected_users = random.sample(all_users, args.n_users)

    output_path = Path("data/audit") / f"AUDIT_{args.log.stem}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for uid in selected_users:
            explanations = user_map.get(uid, {})
            if not explanations:
                continue
            # Collect item ids from explanations
            item_ids = set()
            for _, exp_map in explanations.items():
                if isinstance(exp_map, dict):
                    item_ids.update(exp_map.keys())

            items_subset = {iid: item_metadata.get(iid) for iid in item_ids if iid in item_metadata}
            user_profile = user_profiles.get(uid, {})

            prompt = PROMPT_TEMPLATE.format(
                user_profile=json.dumps(user_profile, ensure_ascii=False),
                item_metadata=json.dumps(items_subset, ensure_ascii=False),
                ranking_explanations=json.dumps(explanations, ensure_ascii=False),
                user_id=uid,
            )

            out.write(json.dumps({"user_id": uid, "prompt": prompt}, ensure_ascii=False) + "\n")

    print(f"Wrote prompts for {len(selected_users)} users to {output_path}")


if __name__ == "__main__":
    main()
