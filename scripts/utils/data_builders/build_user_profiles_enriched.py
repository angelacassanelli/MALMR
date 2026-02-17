import json
import logging
from pathlib import Path

"""
Enrich user profiles with item category and title from raw metadata.

Reads:
- data/processed/user_profiles.jsonl
- data/processed/item_category_mapping.json
- data/raw/metadata_5core/<category>.jsonl (category_files)

Writes:
- data/processed/user_profiles_enriched.jsonl

For each recent_interaction, adds:
  - itemCategory: category label from item_category_mapping
  - itemTitle: title from the corresponding category raw metadata file

Inputs/outputs are fixed and controlled by constants in this file.
"""

logger = logging.getLogger(__name__)

WORKING_DIR = Path(__file__).resolve().parent
ROOT_DIR = WORKING_DIR.parent.parent.parent
DEFAULT_USER_PROFILES = ROOT_DIR / "data/processed/user_profiles.jsonl"
DEFAULT_OUTPUT = ROOT_DIR / "data/processed/user_profiles_enriched.jsonl"
DEFAULT_RAW_METADATA_DIR = ROOT_DIR / "data/raw/metadata_5core"
DEFAULT_ITEM_CATEGORY_MAPPING = ROOT_DIR / "data/processed/item_category_mapping.json"

category_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]


def load_item_category_mapping(mapping_path):
    if not mapping_path.exists():
        raise FileNotFoundError(f"Item category mapping not found: {mapping_path}")
    with open(mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_items_by_category(user_profiles_path, item_category_mapping):
    items_by_category = {}
    total_interactions = 0
    with open(user_profiles_path, "r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            try:
                user = json.loads(line)
            except json.JSONDecodeError:
                continue
            recent = user.get("recent_interactions") or []
            for interaction in recent:
                if not isinstance(interaction, dict):
                    continue
                item_id = interaction.get("item_id")
                if not item_id:
                    continue
                total_interactions += 1
                category = item_category_mapping.get(item_id)
                if category:
                    items_by_category.setdefault(category, set()).add(item_id)
    logger.info("📌 Collected %s interactions with item_id", total_interactions)
    return items_by_category


def load_titles_by_category(raw_metadata_dir, items_by_category):
    category_to_file = {Path(p).stem: p for p in category_files}
    titles = {}
    for category, item_ids in items_by_category.items():
        file_name = category_to_file.get(category)
        if not file_name:
            logger.warning("⚠️ No raw metadata file for category: %s", category)
            continue
        input_path = raw_metadata_dir / file_name
        if not input_path.exists():
            logger.warning("⚠️ Raw metadata file not found: %s", input_path)
            continue
        remaining = set(item_ids)
        with open(input_path, "r", encoding="utf-8") as fin:
            for line in fin:
                if not remaining:
                    break
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                item_id = item.get("parent_asin")
                if item_id in remaining:
                    titles[item_id] = item.get("title")
                    remaining.remove(item_id)
        logger.info(
            "✅ Category %s: found %s/%s titles",
            category, len(item_ids) - len(remaining), len(item_ids)
        )
    return titles


def enrich_profiles(user_profiles_path, output_path, item_category_mapping, titles):
    enriched = 0
    with open(user_profiles_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            try:
                user = json.loads(line)
            except json.JSONDecodeError:
                continue
            recent = user.get("recent_interactions") or []
            for interaction in recent:
                if not isinstance(interaction, dict):
                    continue
                item_id = interaction.get("item_id")
                if not item_id:
                    continue
                category = item_category_mapping.get(item_id)
                if category:
                    interaction["item_category"] = category
                if item_id in titles:
                    interaction["item_title"] = titles[item_id]
                enriched += 1
            fout.write(json.dumps(user, ensure_ascii=False) + "\n")
    logger.info("✅ Enriched %s interactions", enriched)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    item_category_mapping = load_item_category_mapping(DEFAULT_ITEM_CATEGORY_MAPPING)

    items_by_category = collect_items_by_category(DEFAULT_USER_PROFILES, item_category_mapping)
    titles = load_titles_by_category(DEFAULT_RAW_METADATA_DIR, items_by_category)
    enrich_profiles(DEFAULT_USER_PROFILES, DEFAULT_OUTPUT, item_category_mapping, titles)


if __name__ == "__main__":
    main()
