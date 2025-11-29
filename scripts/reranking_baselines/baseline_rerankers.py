import json
import glob
import pandas as pd
from tqdm import tqdm
from rerankers import Reranker, Document

# ==========================================================
# CONFIGURATION
# ==========================================================
TARGET_USER = "AGGT5UFYU5SSU5D27WXQL64CBETA"  # user to rerank
RECS_FILE = "data/recommendations/ItemKNN.tsv"      # recommendations file
REVIEWS_PATH = "data/raw/reviews_5core/*.jsonl"
METADATA_PATH = "data/raw/metadata_5core/*.jsonl"

# ==========================================================
# Load user recommendations (TSV)
# ==========================================================
recs_df = pd.read_csv(RECS_FILE, sep="\t", header=None, names=["userId", "parent_asin", "score"])
user_recs = recs_df[recs_df['userId'] == TARGET_USER].copy()

if user_recs.empty:
    raise ValueError(f"User {TARGET_USER} has no recommendations in {RECS_FILE}")

target_asins = set(user_recs['parent_asin'].unique())

# ==========================================================
# Load reviews
# ==========================================================
item_reviews = {asin: [] for asin in target_asins}
item_ratings = {asin: [] for asin in target_asins}
item_timestamps = {asin: [] for asin in target_asins}

for rev_file in sorted(glob.glob(REVIEWS_PATH)):
    with open(rev_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {rev_file}"):
            review = json.loads(line)
            asin = review["parent_asin"]
            if asin in target_asins:
                text = " ".join([review.get("title", ""), review.get("text", "")])
                item_reviews[asin].append(text)
                item_ratings[asin].append(str(review.get("rating", "")))
                item_timestamps[asin].append(str(review.get("timestamp", "")))

# ==========================================================
# Load metadata
# ==========================================================
item_meta = {asin: {} for asin in target_asins}

for meta_file in sorted(glob.glob(METADATA_PATH)):
    with open(meta_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {meta_file}"):
            obj = json.loads(line)
            asin = obj.get("parent_asin")
            if asin in target_asins:
                text_parts = [
                    str(obj.get("title", "")),
                    " ".join(obj.get("description", [])),
                    " ".join(obj.get("features", [])),
                    json.dumps(obj.get("details", {}))
                ]
                item_meta[asin]["text"] = " ".join(text_parts)
                item_meta[asin]["title"] = obj.get("title", "")
                item_meta[asin]["main_category"] = obj.get("main_category", "")
                item_meta[asin]["price"] = float(obj.get("price", 0.0)) if obj.get("price") else 0.0

# ==========================================================
# Build combined text for reranking
# ==========================================================
documents = []
for idx, asin in enumerate(user_recs['parent_asin']):
    reviews_text = " ".join(item_reviews.get(asin, []))
    # metadata_text = item_meta.get(asin, {}).get("text", "")
    # full_text = f"{reviews_text} {metadata_text}"
    metadata_info = {
        "title": item_meta.get(asin, {}).get("title", ""),
        "main_category": item_meta.get(asin, {}).get("main_category", ""),
        "price": item_meta.get(asin, {}).get("price", 0.0)
    }
    documents.append(Document(text=reviews_text, doc_id=asin, metadata=metadata_info))

# ==========================================================
# Initialize reranker
# ==========================================================
ranker = Reranker('cross-encoder')

# ==========================================================
# Use the original scores to construct a query
# ==========================================================
# We'll use a dummy query like "rank products for user"
query = "User likes electronics products"

# ==========================================================
# Rerank
# ==========================================================
results = ranker.rank(query=query, docs=documents)

# ==========================================================
# Convert results to DataFrame
# ==========================================================
reranked_list = []
for res in results.results:
    asin = res.doc_id
    title = res.metadata.get("title", "")
    category = res.metadata.get("main_category", "")
    reranked_list.append({
        "parent_asin": asin,
        "score": res.score,        
        "category": category,
        "title": title
    })

reranked_df = pd.DataFrame(reranked_list).sort_values("score", ascending=False).reset_index(drop=True)

# ==========================================================
# Print TOP-10 reranked items
# ==========================================================
print("\n⭐ Top 10 reranked items")
print(reranked_df.head(10).to_string(index=False))
