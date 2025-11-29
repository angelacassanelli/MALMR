import json
import glob
import pandas as pd
import numpy as np
from pyversity import diversify, Strategy
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from sklearn.preprocessing import OneHotEncoder

# ==========================================================
# CONFIGURATION — change only these variables
# ==========================================================
TARGET_USER = "AGGT5UFYU5SSU5D27WXQL64CBETA"       # target user ID
RECS_FILE = "data/recommendations/ItemKNN.tsv"      # recommendations file
REVIEWS_PATH = "data/raw/reviews_5core/*.jsonl"
METADATA_PATH = "data/raw/metadata_5core/*.jsonl"
# ==========================================================


# ==========================================================
# Reranking function (MMR-based)
# ==========================================================
def rerank_and_print(user_recs, embeddings, scores, diversity, top_n=10):
    """
    Runs MMR diversification and prints the TOP-N reranked items.
    """
    diversified_result = diversify(
        embeddings=embeddings,
        scores=scores,
        k=len(scores),
        strategy=Strategy.MMR,
        diversity=diversity
    )
    
    reranked = user_recs.iloc[diversified_result.indices].copy()
    reranked['diversified_score'] = diversified_result.selection_scores
    
    reranked['title'] = reranked['parent_asin'].apply(lambda x: item_meta[x].get("title", "") if x in item_meta else "")
    reranked['category'] = reranked['parent_asin'].apply(lambda x: item_meta[x].get("main_category", "") if x in item_meta else "")
    
    reranked = reranked.sort_values("diversified_score", ascending=False).reset_index(drop=True)
    
    print(f"\n⭐ Top {top_n} reranked items (diversity={diversity})")
    print(
        reranked.head(top_n)[["parent_asin", "score", "diversified_score", "category", "title"]]
        .rename(columns={"score":"original_score"})
        .to_string(index=False)
    )
    
    return reranked


# ==========================================================
# Load user recommendations
# ==========================================================
recs_df = pd.read_csv(RECS_FILE, sep="\t", header=None, names=["userId","parent_asin","score"])
user_recs = recs_df[recs_df['userId'] == TARGET_USER].copy()

if user_recs.empty:
    raise ValueError(f"User {TARGET_USER} has no recommendations in file {RECS_FILE}")

target_asins = set(user_recs['parent_asin'].unique())


# ==========================================================
# Load embedding model
# ==========================================================
model = SentenceTransformer('all-mpnet-base-v2')

# Data structures
item_texts = {asin: [] for asin in target_asins}
item_ratings = {asin: [] for asin in target_asins}
item_timestamps = {asin: [] for asin in target_asins}
item_meta = {asin: {} for asin in target_asins}


# ==========================================================
# Read review files
# ==========================================================
for rev_file in sorted(glob.glob(REVIEWS_PATH)):
    with open(rev_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {rev_file}", unit="lines"):
            review = json.loads(line)
            asin = review["parent_asin"]

            if asin in target_asins:

                full_text = " ".join([
                    review.get("title", ""),
                    review.get("text", "")
                ])

                item_texts[asin].append(full_text)
                item_ratings[asin].append(review.get("rating", 0.0))
                item_timestamps[asin].append(review.get("timestamp", 0.0))


# ==========================================================
# Read metadata files
# ==========================================================
all_categories = []

for meta_file in sorted(glob.glob(METADATA_PATH)):
    with open(meta_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {meta_file}", unit="lines"):
            obj = json.loads(line)
            asin = obj.get("parent_asin")

            if asin in target_asins:

                text_parts = [
                    str(obj.get("title", "")),
                    " ".join(obj.get("description", [])),
                    " ".join(obj.get("features", [])),
                    json.dumps(obj.get("details", {}))
                ]

                item_texts[asin].append(" ".join(text_parts))

                item_meta[asin]["price"] = float(obj.get("price", 0.0)) if obj.get("price") else 0.0
                item_meta[asin]["main_category"] = obj.get("main_category", "")
                item_meta[asin]["title"] = obj.get("title", "")  # only for print

                all_categories.append(obj.get("main_category", ""))


# ==========================================================
# One-hot category encoder
# ==========================================================
enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
enc.fit(np.array(all_categories).reshape(-1,1))


# ==========================================================
# Build combined embeddings (text + metadata + numeric)
# ==========================================================
item_embeddings = {}

max_timestamp = max([max(ts) for ts in item_timestamps.values() if ts] or [1])

for asin in tqdm(target_asins, desc="Building embeddings"):

    texts = item_texts[asin]
    if texts:
        text_emb = model.encode([" ".join(texts)], convert_to_numpy=True)[0]
    else:
        text_emb = np.zeros(model.get_sentence_embedding_dimension())

    # Numeric features
    ratings = item_ratings[asin]
    timestamps = item_timestamps[asin]

    rating_norm = ((np.mean(ratings) - 1) / 4) if ratings else 0.0
    timestamp_norm = (np.mean(timestamps) / max_timestamp) if timestamps else 0.0

    # Metadata
    meta = item_meta[asin]
    price_norm = meta.get("price", 0.0) / 1000
    category_vec = enc.transform(
        np.array([meta.get("main_category","")]).reshape(1,-1)
    )[0]

    # Final combined embedding
    item_embeddings[asin] = np.concatenate([
        [rating_norm, timestamp_norm, price_norm],
        category_vec,
        text_emb
    ])


# ==========================================================
# Prepare reranking input
# ==========================================================
user_recs = user_recs[user_recs['parent_asin'].isin(item_embeddings)]
embeddings = np.array([item_embeddings[item] for item in user_recs['parent_asin']])
scores = user_recs['score'].values


# ==========================================================
# Print TOP-10 original recommendations
# ==========================================================
print("\n📌 Top 10 original recommendations")
print(
    user_recs.sort_values("score", ascending=False)
    .head(10)[["parent_asin","score"]]
    .rename(columns={"score": "original_score"})
    .to_string(index=False)
)


# ==========================================================
# Run reranking for multiple diversity levels
# ==========================================================
diversity_values = [0, 0.5, 1]
reranked_results = {}

for d in diversity_values:
    reranked_results[d] = rerank_and_print(
        user_recs, embeddings, scores, diversity=d
    )
