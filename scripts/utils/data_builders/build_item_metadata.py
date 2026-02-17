import pathlib, orjson, spacy, math, re, logging, time, tempfile, argparse
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

"""
Item metadata processing with noun phrase extraction and ranking.

This script reads raw Amazon metadata JSONL files and builds a structured
item card for each product. It extracts noun phrases (NPs) from text, ranks
them with TF-IDF and NPMI, and writes a JSONL output file.

Pipeline (streaming, two-pass):
1) Pass 1 (streaming extraction)
   - Load metadata per category JSONL.
   - Build a single text per item from features and description.
   - Run spaCy noun-chunk extraction on batched text.
   - Normalize and filter NPs.
   - Write temp JSONL records: {meta, category, nps}.
   - Update global counters for NPMI.

2) Pass 2 (scoring + output)
   - Fit TF-IDF on all NP lists from the temp file.
   - For each item, compute TF-IDF and NPMI scores.
   - Combine scores and keep the top MAX_NOUNPHRASES.
   - Write the final item card to output JSONL.

Ratings:
- rating_number is computed from train interactions TSV.
- average_rating is not included in the output.

Optional:
- You can restrict processing to items present in recommendations files.
"""
logger = logging.getLogger(__name__)

# ---------------- PATHS ----------------
# Base paths for raw inputs and processed output files.
metadata_path = pathlib.Path("data/raw/metadata_5core")
train_interactions_file = pathlib.Path("data/recommendations/user_item_ratings_train.tsv")
recommendations_files = [
    pathlib.Path("data/recommendations/ItemKNN.tsv"),
    pathlib.Path("data/recommendations/UserKNN.tsv"),
    pathlib.Path("data/recommendations/BPRMFBatch.tsv"),
    pathlib.Path("data/recommendations/MultiVAE.tsv"),
]
output_path = pathlib.Path("data/processed")
output_path.mkdir(parents=True, exist_ok=True)
output_file = output_path / "item_metadata.jsonl"

# Category-specific JSONL sources to merge.
category_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

# Toggle smaller runs for quick iteration.
TEST_MODE = False  # limit processing for faster dev runs
MAX_TEST_ITEMS= 100  # items per category when TEST_MODE is on

# Recommendation-driven filtering (optional).
# If TEST_MODE is True, the recommendation filter is ignored.
USE_RECOMMENDATION_ITEMS_ONLY = True  # if True, process only items present in recommendations files

# spaCy pipeline batching/parallelization.
N_PROCESSES = 3  # spaCy worker processes for nlp.pipe
BATCH_SIZE = 500  # docs per spaCy batch

# Scoring and filtering hyperparameters.
MAX_NOUNPHRASES = 10  # max NPs stored per item
MIN_CONTENT_TOKENS = 2  # minimum non-stopword tokens in an NP
MIN_CONTENT_RATIO = 0.5  # minimum content-token ratio in an NP
MAX_NP_TOKENS = 8  # maximum tokens allowed per NP
ALPHA = 0.7  # TF-IDF vs NPMI weighting in combined score
USE_OOV_FILTER = True  # drop NPs with too many OOV tokens
MAX_OOV_RATIO = 0.4  # max allowed OOV ratio (if enabled)

# ---------------- LOAD NLP ----------------
# Load spaCy model once for noun chunk extraction.
logger.info("🧠 Loading spaCy model…")
nlp = spacy.load("en_core_web_lg", disable=["ner"])
logger.info("✅ spaCy model loaded!")

# ---------------- STOPWORDS ----------------
# Single-word stopwords to suppress generic or non-semantic tokens.
STOPWORDS = set([
    # 1️⃣ Pronouns / Personal references
    "i","you","it","he","she","we","they","them","my","mine","your","yours","its","his","her","hers","our","ours","their","theirs",
    # 2️⃣ Articles / Demonstratives / General determiners
    "the","a","an","this","that","these","those","everything","something","anything","nothing",
    # 3️⃣ Prepositions
    "to","for","with","and","or","of","in","on","at","from","about","into","over","under","out","up","down","off",
    # 4️⃣ Adverbs / Qualifiers / Modifiers
    "all","only","also","even","just","really","very","more","most","such","well","too","here","there","now","then","once","ever","never",
    # 5️⃣ Product / Item generic terms
    "product","item","feature","features","specification","specifications",
    "type","kind",
    # 6️⃣ Verbs / Actions related to product
    "use","uses","using","used","make","makes","made","material","body","part","parts","piece","pieces","way",
    "fit","fits","fitting","work","works","working","provide","provides","include","includes","contain","contains",
    # 7️⃣ Product inclusion / packaging verbs
    "comes","provided","allows","allow","support","supports",
    # 8️⃣ Adverbs of manner / quality descriptors
    "easily","quickly","perfectly","directly","simply",
    # 9️⃣ Packaging / quantity terms
    "set","pack","bundle","lot","box","case","kit","each","pcs","piece","pieces","pair","pairs","count","qty","quantity","packaging",
    # 1️⃣0️⃣ Commerce / logistics
    "amazon","seller","brand","store","shop","shipping","delivery","return","returns","warranty","guarantee",
    # 1️⃣1️⃣ Measurement / units (generic)
    "inch","inches","cm","mm","meter","meters","metre","metres","ft","feet","yard","yards",
    "oz","lb","lbs","pound","pounds","g","gram","grams","kg","kilogram","kilograms",
    "ml","l","liter","litre","liters","litres",
    "w","watt","watts","v","volt","volts","mah","wh","kw","kv",
    # 1️⃣2️⃣ Technical specs (non-semantic)
    "voltage","wattage","amperage","amp","amps","current","resistance","ohm","ohms",
    "frequency","hz","khz","mhz","ghz","rpm","psi","bar",
    "capacity","power","speed","torque","pressure","resolution","pixel","pixels","dpi",
    "lumens","lumen","kelvin","k","degree","degrees","f","c",
    "gb","tb","mb","kb","bit","bits","byte","bytes",
    # 1️⃣3️⃣ Commerce filler / marketing
    "sale","new","newest","latest","upgrade","upgraded","deal","offer"
])

# Hard blocklist for terms that indicate logistics/marketing/service noise.
BLOCKLIST_TOKENS = {
    "discount","coupon","promo","promotion","deal","offer",
    "free","sample","gift","bonus",
    "package","packaging",
    "seller","brand","store","amazon",
    "ship","shipping","shipment","international","buyer",
}

# Tokens that indicate perceived product quality and should be preserved.
QUALITY_TOKENS = {
    "quality","high","premium","durable","sturdy","solid","reliable","well",
    "excellent","good","great","poor","bad","cheap","expensive",
    "soft","comfortable","lightweight","heavy","robust",
}

# Tokens that indicate institutional/certification noise.
BLOCKLIST_TOKENS.update({
    "official","standard","verified","verify","certification","certified",
    "pharmacist","pharmacists","usp",
})

# Hint tokens that often appear in compatibility/accessory lists.
LISTY_HINT_TOKENS = {
    "phone","tablet","laptop","computer","camera","charger","cable","adapter",
    "notebook","book","pen","card","gadget","accessory","accessories",
    "case","cover","pouch","bag",
    "plug","socket","cord",
}

# Unit tokens used to preserve semantic size phrases (e.g., "10 inch").
UNIT_TOKENS = {
    "mm","cm","m","km",
    "in","inch","inches","ft","feet",
    "oz","lb","lbs","g","kg",
    "ml","l","liter","litre",
    "w","v","mah","wh","kw","kv",
}

# ---------------- UTILITIES ----------------
# Safe dict access with a default for missing/empty fields.
def safe_get(d, key, default="unknown"):
    val = d.get(key, default)
    if val in (None, ""):
        return default
    return val

# Normalize raw text before spaCy processing.
def clean_text(text):
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"[^\w\s\-/+]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Lemmatize and normalize noun chunks while preserving number+unit pairs.
def normalize_np(span):
    tokens = [t for t in span if not t.is_space and not t.is_punct]
    normalized = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.like_num and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if nxt.lemma_.lower() in UNIT_TOKENS:
                # Keep number+unit together for semantic size info.
                normalized.append(f"{tok.text.lower()}_{nxt.lemma_.lower()}")
                i += 2
                continue
        normalized.append(tok.lemma_.lower())
        i += 1
    text = " ".join(normalized)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text, tokens

# Heuristic validation for noun phrases.
def is_valid_np(np_text, tokens=None):
    if not np_text:
        return False
    if np_text.isdigit():
        return False
    if tokens is None:
        tokens = []
    if tokens and len(tokens) > MAX_NP_TOKENS:
        return False
    if tokens and any(not t.text.isascii() for t in tokens):
        return False
    if tokens and any(re.match(r"^\d+x$", t.text.lower()) for t in tokens):
        return False
    has_quality = tokens and any(t.lemma_.lower() in QUALITY_TOKENS for t in tokens)
    if tokens and not has_quality and any(t.lemma_.lower() in BLOCKLIST_TOKENS for t in tokens):
        return False
    # Drop phrases that are only numeric tokens.
    if tokens and all(t.like_num for t in tokens):
        return False
    if tokens and any(t.is_alpha and len(t.text) == 1 for t in tokens):
        return False
    # Content tokens exclude stopwords and spaCy stopwords.
    content_tokens = [
        t for t in tokens
        if t.lemma_.lower() not in STOPWORDS and not t.is_stop
    ]
    # Require minimum content or accept explicit number+unit phrases.
    if len(content_tokens) < MIN_CONTENT_TOKENS or len(np_text) > 120:
        has_number = any(t.like_num for t in tokens)
        has_unit = any(t.lemma_.lower() in UNIT_TOKENS for t in tokens)
        if not (has_number and has_unit):
            return False
    if tokens:
        noun_like = [t for t in tokens if t.pos_ in ("NOUN", "PROPN")]
        adj_like = [t for t in tokens if t.pos_ == "ADJ"]
        if len(tokens) >= 6 and len(noun_like) >= 5 and not adj_like:
            if any(t.lemma_.lower() in LISTY_HINT_TOKENS for t in tokens):
                return False
        consecutive_prop = 0
        for t in tokens:
            if t.pos_ == "PROPN":
                consecutive_prop += 1
                if consecutive_prop >= 2:
                    return False
            else:
                consecutive_prop = 0
        # Enforce density of content tokens.
        if len(content_tokens) / len(tokens) < MIN_CONTENT_RATIO:
            return False
        # Optional OOV filter to remove noisy tokens.
        if USE_OOV_FILTER:
            alpha_tokens = [t for t in tokens if t.is_alpha]
            if alpha_tokens:
                oov_ratio = sum(1 for t in alpha_tokens if t.is_oov) / len(alpha_tokens)
                if oov_ratio > MAX_OOV_RATIO:
                    return False
        # Keep only adjective/noun/proper noun sequences.
        allowed_pos = {"ADJ", "NOUN", "PROPN"}
        if any(t.pos_ not in allowed_pos for t in tokens):
            return False
        if not any(t.pos_ in ("NOUN", "PROPN") for t in tokens):
            return False
    return True

# Extract and deduplicate noun phrases per document.
def extract_nps(docs):
    results = []
    for doc in docs:
        nps = []
        seen = set()
        candidates = []
        for np in doc.noun_chunks:
            phrase, tokens = normalize_np(np)
            if phrase:
                candidates.append(phrase)
            content_key = " ".join([t for t in phrase.split() if t not in STOPWORDS])
            key = content_key if content_key else phrase
            if is_valid_np(phrase, tokens) and key not in seen:
                nps.append(phrase)
                seen.add(key)
        if not nps:
            for phrase in candidates:
                if phrase and not phrase.isdigit():
                    nps.append(phrase)
                    break
        results.append(nps)
    return results

def iter_temp_nps(temp_path):
    with open(temp_path, "rb") as fin:
        for line in fin:
            rec = orjson.loads(line)
            yield rec["nps"]

def iter_temp_records(temp_path, batch_size):
    batch = []
    with open(temp_path, "rb") as fin:
        for line in fin:
            batch.append(orjson.loads(line))
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

def compute_npmi_for_item(nps, category, np_counter, cat_counter, co_counter, total_docs, smoothing=1.0):
    if not nps:
        return {}
    vocab_np = max(len(np_counter), 1)
    vocab_cat = max(len(cat_counter), 1)
    scores = {}
    for np in nps:
        p_np = (np_counter.get(np, 0) + smoothing) / (total_docs + smoothing * vocab_np)
        p_cat = (cat_counter.get(category, 0) + smoothing) / (total_docs + smoothing * vocab_cat)
        p_co = (co_counter.get((np, category), 0) + smoothing) / (
            total_docs + smoothing * vocab_np * vocab_cat
        )
        pmi = math.log2(p_co / (p_np * p_cat))
        denom = -math.log2(p_co)
        if denom == 0:
            scores[np] = 0.0
        else:
            scores[np] = pmi / denom
    return scores

def load_items_from_recommendations(recommendations_path):
    item_ids = set()
    skipped = 0
    if not recommendations_path.exists():
        logger.warning("⚠️ Recommendations file not found: %s", recommendations_path)
        return item_ids
    with open(recommendations_path, "r", encoding="utf-8") as fin:
        for line in fin:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                skipped += 1
                continue
            item_ids.add(parts[1])
    if skipped:
        logger.warning("⚠️ Skipped %s malformed lines in %s", skipped, recommendations_path)
    logger.info(
        "📌 Loaded %s unique item IDs from %s",
        len(item_ids), recommendations_path
    )
    return item_ids

# Aggregate average rating and rating count from train interactions TSV.
def load_item_ratings(train_path):
    rating_stats = {}
    if not train_path.exists():
        logger.error("❌ Missing train interactions file: %s", train_path)
        return rating_stats
    logger.info("📊 Loading ratings from train interactions: %s", train_path)
    try:
        with open(train_path, "r", encoding="utf-8") as fin:
            for line in fin:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                item_id = parts[1]
                try:
                    rating = float(parts[2])
                except (TypeError, ValueError):
                    continue
                total, count = rating_stats.get(item_id, (0.0, 0))
                rating_stats[item_id] = (total + rating, count + 1)
    except Exception as exc:
        logger.error("❌ Failed reading ratings from %s: %s", train_path, exc)
    return rating_stats

def get_rating_stats(item_id, rating_stats):
    stats = rating_stats.get(item_id)
    if not stats:
        return None, 0
    total, count = stats
    if count == 0:
        return None, 0
    return total / count, count

# Normalize per-item score maps to [0,1] for combination.
def normalize_scores(scores):
    if not scores:
        return {}
    values = list(scores.values())
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return {k: 1.0 for k in scores}
    return {k: (v - min_val) / (max_val - min_val) for k, v in scores.items()}

# ---------------- BUILD ITEM CARD ----------------
# Build the final JSON-compatible item representation.
def build_item_card(meta, combined_nps, rating_stats):
    item_id = safe_get(meta, "parent_asin")
    avg_rating, rating_count = get_rating_stats(item_id, rating_stats)
    return {
        "item_id": item_id,
        "metadata": {
            "title": safe_get(meta, "title"),
            "category": {
                "main": safe_get(meta, "main_category"),
                "path": meta.get("categories", [])
            },
            "store": safe_get(meta, "store"),
            "price": safe_get(meta, "price"),
            "attributes": meta.get("details", {}),
        },
        "quality": {
            # "average_rating": avg_rating,
            "rating_number": rating_count,
        },
        "item_descriptors": combined_nps[:MAX_NOUNPHRASES]
    }

# ---------------- MAIN ----------------
# End-to-end pipeline: load, extract, rank, and write items.
def main():
    global TEST_MODE
    global MAX_TEST_ITEMS
    global USE_RECOMMENDATION_ITEMS_ONLY
    global recommendations_files
    global train_interactions_file
    global N_PROCESSES
    global BATCH_SIZE

    parser = argparse.ArgumentParser(description="Build item metadata with NP extraction and ranking.")
    parser.add_argument("--test-mode", action="store_true", default=TEST_MODE,
                        help="Enable TEST_MODE to cap items per category.")
    parser.add_argument("--max-test-items", type=int, default=MAX_TEST_ITEMS,
                        help="Max items per category when TEST_MODE is enabled.")
    parser.add_argument("--use-recommendation-items-only", action="store_true",
                        default=USE_RECOMMENDATION_ITEMS_ONLY,
                        help="Process only items present in recommendations TSV.")
    parser.add_argument("--recommendations-file", action="append", default=None,
                        help="Recommendations TSV(s) (user_id, item_id, ...). Can be passed multiple times.")
    parser.add_argument("--train-interactions-file", type=pathlib.Path,
                        default=train_interactions_file,
                        help="Train interactions TSV (user_id, item_id, rating).")
    parser.add_argument("--n-processes", type=int, default=N_PROCESSES,
                        help="spaCy worker processes for nlp.pipe.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="spaCy batch size for nlp.pipe.")
    args = parser.parse_args()

    TEST_MODE = bool(args.test_mode)
    MAX_TEST_ITEMS = int(args.max_test_items)
    USE_RECOMMENDATION_ITEMS_ONLY = bool(args.use_recommendation_items_only)
    if args.recommendations_file:
        recommendations_files = [pathlib.Path(p) for p in args.recommendations_file]
    train_interactions_file = args.train_interactions_file
    N_PROCESSES = int(args.n_processes)
    BATCH_SIZE = int(args.batch_size)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    logger.info("🏗️ Building items metadata with TF-IDF + PMI ranking…")
    start_time = time.perf_counter()

    rating_stats = load_item_ratings(train_interactions_file)
    missing_ratings = 0
    allowed_items = None
    if TEST_MODE:
        logger.info("🧪 TEST_MODE active: item filter disabled.")
    elif USE_RECOMMENDATION_ITEMS_ONLY:
        allowed_items = set()
        for rec_path in recommendations_files:
            allowed_items |= load_items_from_recommendations(rec_path)
        logger.info("📦 Total unique items from recommendations (all models): %s", len(allowed_items))
        if not allowed_items:
            logger.warning("⚠️ Item filter enabled but no item IDs loaded.")

    unique_items = 0
    seen_items = set()
    np_counter = Counter()
    cat_counter = Counter()
    co_counter = Counter()
    total_docs = 0
    total_nps = 0
    filtered_out = 0
    found_items = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_path = pathlib.Path(tmpdir) / "items_with_nps.jsonl"
        logger.info("📝 Extracting NP from texts (streaming)…")
        with open(temp_path, "wb") as temp_out:
            batch_texts = []
            batch_metas = []
            batch_cats = []

            def flush_batch():
                nonlocal total_docs, total_nps
                if not batch_texts:
                    return
                docs = list(nlp.pipe(batch_texts, n_process=N_PROCESSES, batch_size=BATCH_SIZE))
                raw_nps = extract_nps(docs)
                for meta, category, nps in zip(batch_metas, batch_cats, raw_nps):
                    total_docs += 1
                    total_nps += len(nps)
                    cat_counter[category] += 1
                    for np in set(nps):
                        np_counter[np] += 1
                        co_counter[(np, category)] += 1
                    record = {"meta": meta, "category": category, "nps": nps}
                    temp_out.write(orjson.dumps(record) + b"\n")
                batch_texts.clear()
                batch_metas.clear()
                batch_cats.clear()

            for category_file in category_files:
                input_file = metadata_path / category_file
                logger.info("📦 Loading category: %s", category_file)
                try:
                    with open(input_file, "rb") as fin:
                        for idx, line in enumerate(fin):
                            if TEST_MODE and idx >= MAX_TEST_ITEMS:
                                break
                            meta = orjson.loads(line)
                            asin = meta.get("parent_asin")
                            if not asin or asin in seen_items:
                                logger.warning("⚠️ Skipping item with missing or duplicate ASIN: %s", asin)
                                continue
                            if allowed_items is not None and asin not in allowed_items:
                                filtered_out += 1
                                continue
                            seen_items.add(asin)
                            unique_items += 1
                            if allowed_items is not None:
                                found_items += 1
                            category = meta.get("main_category", "unknown")
                            feats = meta.get("features", [])
                            if isinstance(feats, str):
                                feats = [feats]
                            descs = meta.get("description", [])
                            if isinstance(descs, str):
                                descs = [descs]
                            parts = [str(p) for p in feats + descs if p not in (None, "")]
                            text = clean_text(" ".join(parts))
                            batch_texts.append(text)
                            batch_metas.append(meta)
                            batch_cats.append(category)
                            if len(batch_texts) >= BATCH_SIZE:
                                flush_batch()
                except Exception as e:
                    logger.error("❌ Error reading %s: %s", category_file, e)
                    continue

            flush_batch()

        if total_docs == 0:
            logger.warning("⚠️ No items found. Exiting.")
            return

        avg_nps = total_nps / total_docs if total_docs else 0.0
        logger.info("ℹ️ Average NPs per item: %.2f", avg_nps)
        if allowed_items is not None:
            logger.info("✅ Processed %s items from recommendations.", total_docs)
            logger.info("🚫 Filtered out %s items not in recommendations.", filtered_out)
            missing_allowed = max(0, len(allowed_items) - found_items)
            if missing_allowed > 0:
                logger.warning("❗ Recommended items missing in metadata: %s", missing_allowed)

        logger.info("🔢 Ranking TF-IDF…")
        vectorizer = TfidfVectorizer(
            tokenizer=lambda s: s,
            preprocessor=lambda s: s,
            token_pattern=None,
            lowercase=False,
        )
        if np_counter:
            vectorizer.fit(iter_temp_nps(temp_path))
        else:
            logger.warning("⚠️ No noun phrases found. Writing empty semantic profiles.")

        logger.info("📊 Computing NPMI and writing output…")
        with open(output_file, "wb") as fout:
            for batch in iter_temp_records(temp_path, BATCH_SIZE):
                nps_batch = [rec["nps"] for rec in batch]
                tfidf_matrix = vectorizer.transform(nps_batch) if np_counter else None
                for idx, rec in enumerate(batch):
                    nps = rec["nps"]
                    tfidf_scores = {}
                    if tfidf_matrix is not None:
                        for np in nps:
                            col = vectorizer.vocabulary_.get(np)
                            if col is not None:
                                tfidf_scores[np] = float(tfidf_matrix[idx, col])
                    pmi_scores = compute_npmi_for_item(
                        nps, rec["category"], np_counter, cat_counter, co_counter, total_docs
                    )
                    tfidf_norm = normalize_scores(tfidf_scores)
                    pmi_norm = normalize_scores(pmi_scores)
                    all_nps = set(tfidf_norm) | set(pmi_norm)
                    scores = {}
                    for np in all_nps:
                        scores[np] = ALPHA * tfidf_norm.get(np, 0.0) + (1 - ALPHA) * pmi_norm.get(np, 0.0)
                    combined_nps = sorted(scores, key=lambda x: scores[x], reverse=True)
                    card = build_item_card(rec["meta"], combined_nps, rating_stats)
                    if card["quality"]["rating_number"] == 0:
                        missing_ratings += 1
                    try:
                        fout.write(orjson.dumps(card) + b"\n")
                    except Exception as e:
                        logger.error("❌ Error writing item %s: %s", rec["meta"].get("parent_asin", "unknown"), e)

    logger.info("⚠️ Items without ratings: %s", missing_ratings)
    
    elapsed = time.perf_counter() - start_time
    logger.info("🎉 Finished. Total unique items: %s → %s", unique_items, output_file)
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)    
    logger.info("⌛️ Execution time: %02d:%02d:%02d", hours, minutes, seconds)    

if __name__ == "__main__":
    main()
