import pathlib, orjson, spacy, math, re
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

"""
📦 Item Metadata Processing with Noun Phrase Extraction, TF-IDF, and PMI Ranking

This script processes raw product metadata JSONL files to generate a structured
semantic profile for each item. The main focus is on extracting high-quality 
noun phrases (NPs) from item features and descriptions, ranking them using 
TF-IDF and Pointwise Mutual Information (PMI), and storing the results in a 
single JSONL output file.

Workflow:

1. Load Metadata
   - Loads product metadata from multiple category-specific JSONL files.
   - Handles missing or duplicate ASINs with warnings.
   - Limits processing to the first 100 items per category for testing.

2. Text Preprocessing
   - Concatenates features and descriptions into a single text string per item.
   - Cleans text by removing emojis, symbols, and extra spaces.
   - Converts text to lowercase.

3. Noun Phrase Extraction
   - Uses spaCy NLP to extract noun chunks (NPs) from text.
   - Filters NPs based on:
       • Minimum number of meaningful words (≥2)
       • Maximum character length (≤120)
       • Minimum ratio of non-stopwords (≥0.4)
       • Part-of-speech pattern: only sequences of adjectives and nouns (Adj* Noun+)
   - Removes generic or non-informative words using an extensive stopword list.

4. Ranking Noun Phrases
   - Computes **TF-IDF** scores per NP across the corpus.
   - Computes **PMI** scores between each NP and the item's main category.
   - Combines TF-IDF and PMI using a weighted formula: `combined_score = alpha * TF-IDF + (1-alpha) * PMI`.

5. Build Item Cards
   - Generates a structured dictionary for each item containing:
       • Basic metadata (title, category path, store, price, attributes)
       • Quality metrics (average rating, rating count)
       • Semantic profile with ranked noun phrases (combined TF-IDF + PMI)
   - Omits `bought_together` information.

6. Output
   - Writes processed item cards to a JSONL file for downstream tasks.
   - Logs warnings for missing data or errors during processing.

Key Parameters:
- MAX_NOUNPHRASES: Maximum number of NPs to keep per item.
- ALPHA: Weight for combining TF-IDF and PMI scores.
- BATCH_SIZE and N_PROCESSES: Controls spaCy NLP batching and parallelism.

Requirements:
- Python 3.8+
- spaCy (en_core_web_md model)
- scikit-learn
- orjson
- tqdm

spaCy Model Installation
Before running the script, make sure to install spaCy and download the required English model:

> pip install spacy
> python -m spacy download en_core_web_md

The script is designed for robustness, with logging for missing data,
duplicate ASINs, and write errors. Progress bars and emojis are used to
track processing visually.
"""

# ---------------- PATHS ----------------
metadata_path = pathlib.Path("data/raw/metadata_5core")
output_path = pathlib.Path("data/processed")
output_path.mkdir(parents=True, exist_ok=True)
output_file = output_path / "items_metadata_np.jsonl"

category_files = [
    "Home_and_Kitchen.jsonl",
    "Clothing_Shoes_and_Jewelry.jsonl",
    "Electronics.jsonl",
    "Health_and_Household.jsonl",
    "Tools_and_Home_Improvement.jsonl",
    "Patio_Lawn_and_Garden.jsonl",
]

MAX_NOUNPHRASES = 200
BATCH_SIZE = 500
N_PROCESSES = 1
ALPHA = 0.7  # combination TF-IDF + PMI weight
MAX_TEST_ITEMS= 100
TEST_MODE = True 

# ---------------- LOAD NLP ----------------
print("🧠 Loading spaCy model…")
nlp = spacy.load("en_core_web_md")
print("✅ spaCy model loaded!")

# ---------------- STOPWORDS ----------------
STOPWORDS = set([
    # 1️⃣ Pronouns / Personal references
    "i","you","it","he","she","we","they","them","my","mine","you","its","his","her","our","their",
    # 2️⃣ Articles / Demonstratives / General determiners
    "the","a","an","this","that","these","those","everything","something","anything","nothing",
    # 3️⃣ Prepositions
    "to","for","with","and","or","of","in","on","at","from","about","into","over","under","out","up","down","off",
    # 4️⃣ Adverbs / Qualifiers / Modifiers
    "all","only","also","even","just","really","very","more","most","such","well","too","here","there","now",
    # 5️⃣ Product / Item generic terms
    "product","item","feature","features","specification","specifications","size","weight","dimension","dimensions",
    # 6️⃣ Verbs / Actions related to product
    "use","uses","using","made","made of","material","body","part","parts","set","piece","pieces","way","type",
    # 7️⃣ Product inclusion / packaging verbs
    "includes","contains","comes","provides","allows","fits","works","made","made of",
    # 8️⃣ Adverbs of manner / quality descriptors
    "easily","quickly","perfectly","directly","simply","best",
    # 9️⃣ Packaging / quantity terms
    "set","pack","bundle","lot","box","case","kit","each","pcs","piece","pieces"
])

# ---------------- UTILITIES ----------------
def safe_get(d, key, default="unknown"):
    val = d.get(key, default)
    if val in (None, ""):
        # print(f"⚠️ Warning: missing value for key '{key}' in item {d.get('parent_asin','unknown')}")
        return default
    return val

def clean_np(text):
    # remove emojis and non-alphanumeric symbols
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

def is_valid_np(np_text, np_doc=None):
    words = [w for w in np_text.split() if w not in STOPWORDS]
    if len(words) < 2 or len(np_text) > 120:
        return False
    if len(words)/len(np_text.split()) < 0.4:
        return False
    if np_doc:
        pos_tags = [t.pos_ for t in np_doc]
        if any(p not in ("ADJ","NOUN") for p in pos_tags):
            return False
    return True

def extract_nps(docs):
    results = []
    for doc in docs:
        nps = []
        for np in doc.noun_chunks:
            phrase = clean_np(np.text)
            if is_valid_np(phrase, np):
                nps.append(phrase)
        results.append(nps)
    return results

# ---------------- TF-IDF ----------------
def rank_nps_tfidf(nps_list):
    corpus = [" ".join(nps) for nps in nps_list]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    ranked = []
    for doc_idx, nps in enumerate(nps_list):
        scores = {}
        for np in nps:
            tokens = np.split()
            score = sum(tfidf_matrix[doc_idx, vectorizer.vocabulary_.get(tok,0)] for tok in tokens)
            scores[np] = score
        ranked.append(sorted(scores, key=lambda x: scores[x], reverse=True))
    return ranked

# ---------------- PMI ----------------
def compute_pmi(nps_list, categories):
    np_counter = Counter()
    cat_counter = Counter()
    co_counter = Counter()
    total_docs = len(nps_list)
    for nps, cat in zip(nps_list, categories):
        cat_counter[cat] += 1
        for np in set(nps):
            np_counter[np] += 1
            co_counter[(np, cat)] += 1
    pmi_scores = []
    for nps, cat in zip(nps_list, categories):
        scores = {}
        for np in nps:
            p_np = np_counter[np]/total_docs
            p_cat = cat_counter[cat]/total_docs
            p_co = co_counter.get((np, cat), 1e-6)/total_docs
            scores[np] = math.log((p_co)/(p_np*p_cat)+1e-9)
        pmi_scores.append(scores)
    return pmi_scores

def combine_rankings(tfidf_ranked, pmi_scores_list, alpha=0.7):
    combined_ranked = []
    for doc_idx, nps in enumerate(tfidf_ranked):
        scores = {}
        for i, np in enumerate(nps):
            tfidf_score = len(nps) - i
            pmi_score = pmi_scores_list[doc_idx].get(np,0)
            scores[np] = alpha*tfidf_score + (1-alpha)*pmi_score
        combined_ranked.append(sorted(scores, key=lambda x: scores[x], reverse=True))
    return combined_ranked

# ---------------- BUILD ITEM CARD ----------------
def build_item_card(meta, combined_nps):
    return {
        "item_id": safe_get(meta, "parent_asin"),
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
            "average_rating": safe_get(meta, "average_rating"),
            "rating_number": safe_get(meta, "rating_number"),
        },
        "semantic_profile": {
            "noun_phrases": combined_nps[:MAX_NOUNPHRASES]
        }
    }

# ---------------- MAIN ----------------
def main():
    print("🏗️ Building items metadata with TF-IDF + PMI ranking…")
    unique_items = 0
    seen_items = set()
    all_categories = []

    all_texts = []
    all_metas = []

    # Load files
    for category_file in category_files:
        input_file = metadata_path / category_file
        print(f"📦 Loading category: {category_file}")
        try:
            with open(input_file, "rb") as fin:
                items = [orjson.loads(line) for line in fin]
                if TEST_MODE:
                    items = items[:MAX_TEST_ITEMS] # ⚠️ Limit to first 100 items per category for testing                
        except Exception as e:
            print(f"❌ Error reading {category_file}: {e}")
            continue

        for meta in items:
            asin = meta.get("parent_asin")
            if not asin or asin in seen_items:
                print(f"⚠️ Skipping item with missing or duplicate ASIN: {asin}")
                continue
            seen_items.add(asin)
            unique_items += 1
            all_metas.append(meta)
            main_cat = meta.get("main_category","unknown")
            all_categories.append(main_cat)
            feats = meta.get("features",[])
            if isinstance(feats,str): feats = [feats]
            descs = meta.get("description",[])
            if isinstance(descs,str): descs = [descs]
            all_texts.append(" ".join(feats + descs))

    # NLP extraction
    print("📝 Extracting NP from all texts…")
    docs = list(tqdm(nlp.pipe(all_texts, n_process=N_PROCESSES, batch_size=BATCH_SIZE),
                     total=len(all_texts), desc="🔤 NLP processing"))

    raw_nps = extract_nps(docs)

    # TF-IDF
    print("🔢 Ranking TF-IDF…")
    tfidf_ranked = rank_nps_tfidf(raw_nps)

    # PMI
    print("📊 Computing PMI…")
    pmi_scores = compute_pmi(raw_nps, all_categories)

    # Combine
    print("⚡️ Combining TF-IDF + PMI…")
    combined_nps = combine_rankings(tfidf_ranked, pmi_scores, alpha=ALPHA)

    # Write output
    print("💾 Writing output…")
    with open(output_file, "wb") as fout:
        for meta, nps in tqdm(zip(all_metas, combined_nps),
                              total=len(all_metas), unit="item", desc="📝 Writing items"):
            card = build_item_card(meta, nps)
            try:
                fout.write(orjson.dumps(card)+b"\n")
            except Exception as e:
                print(f"❌ Error writing item {meta.get('parent_asin','unknown')}: {e}")

    print(f"🎉 Finished. Total unique items: {unique_items} → {output_file}")

if __name__ == "__main__":
    main()
