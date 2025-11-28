import json
import glob
import pandas as pd
import numpy as np
from pyversity import diversify, Strategy
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from sklearn.preprocessing import OneHotEncoder

# -----------------------------
# Funzione per reranking
# -----------------------------
def rerank_and_print(user_recs, embeddings, scores, diversity, top_n=10):
    """
    Esegue il reranking MMR e stampa il TOP-N.
    
    Args:
        user_recs (DataFrame): raccomandazioni dell'utente con colonne ['parent_asin', 'score']
        embeddings (np.array): array di embedding per gli item
        scores (np.array): punteggi originali
        diversity (float): parametro di diversità MMR [0,1]
        top_n (int): numero di item da stampare
    Returns:
        DataFrame: user_recs reranked con colonna 'diversified_score'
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
    reranked = reranked.sort_values("diversified_score", ascending=False).reset_index(drop=True)
    
    print(f"\n===== TOP {top_n} RERANKED ITEMS | diversity={diversity} =====")
    print(reranked.head(top_n)[["parent_asin","score","diversified_score"]]
          .rename(columns={"score":"original_score"})
          .to_string(index=False))
    
    return reranked

# -----------------------------
# Percorsi file
# -----------------------------
ItemKNN_path = "data/recommendations/ItemKNN.tsv"
reviews_path = "data/raw/reviews_5core/*.jsonl"
metadata_path = "data/raw/metadata_5core/*.jsonl"

# -----------------------------
# Selezione utente target
# -----------------------------
target_user = "AGGT5UFYU5SSU5D27WXQL64CBETA"
recs_df = pd.read_csv(ItemKNN_path, sep="\t", header=None, names=["userId","parent_asin","score"])
user_recs = recs_df[recs_df['userId']==target_user].copy()
target_asins = set(user_recs['parent_asin'].unique())

# -----------------------------
# Carica modello testuale
# -----------------------------
model = SentenceTransformer('all-mpnet-base-v2')

# -----------------------------
# Dizionari per embedding
# -----------------------------
item_texts = {asin: [] for asin in target_asins}
item_ratings = {asin: [] for asin in target_asins}
item_timestamps = {asin: [] for asin in target_asins}
item_meta = {asin: {} for asin in target_asins}

# -----------------------------
# Lettura recensioni
# -----------------------------
reviews_files = sorted(glob.glob(reviews_path))
for rev_file in reviews_files:
    with open(rev_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {rev_file}", unit="lines"):
            review = json.loads(line)
            asin = review["parent_asin"]
            if asin in target_asins:
                text_combined = " ".join([
                    review.get("title",""),
                    review.get("text","")
                ])
                item_texts[asin].append(text_combined)
                item_ratings[asin].append(review.get("rating", 0.0))
                item_timestamps[asin].append(review.get("timestamp", 0.0))

# -----------------------------
# Lettura metadata
# -----------------------------
metadata_files = sorted(glob.glob(metadata_path))
all_categories = []
for meta_file in metadata_files:
    with open(meta_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {meta_file}", unit="lines"):
            obj = json.loads(line)
            asin = obj.get("parent_asin")
            if asin in target_asins:
                # Metti tutto il testo dei metadata come stringa
                text_parts = [
                    str(obj.get("title","")),
                    " ".join(obj.get("description", [])),
                    " ".join(obj.get("features", [])),
                    json.dumps(obj.get("details", {})) 
                ]
                item_texts[asin].append(" ".join(text_parts))
                
                # Feature numeriche
                item_meta[asin]["price"] = float(obj.get("price", 0.0)) if obj.get("price") else 0.0
                item_meta[asin]["main_category"] = obj.get("main_category","")
                all_categories.append(obj.get("main_category",""))

# -----------------------------
# One-hot encoding categoria
# -----------------------------
enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
enc.fit(np.array(all_categories).reshape(-1,1))

# -----------------------------
# Costruzione embedding combinato
# -----------------------------
item_embeddings = {}
for asin in tqdm(target_asins, desc="Building embeddings"):
    # Embedding testuale
    texts = item_texts[asin]
    text_emb = model.encode([" ".join(texts)], convert_to_numpy=True)[0] if texts else np.zeros(model.get_sentence_embedding_dimension())
    
    # Feature numeriche
    ratings = item_ratings[asin]
    timestamps = item_timestamps[asin]
    rating_norm = ((np.mean(ratings)-1)/4) if ratings else 0.0
    timestamp_norm = np.mean(timestamps)/max([max(ts) for ts in item_timestamps.values() if ts]) if timestamps else 0.0
    meta = item_meta[asin]
    price_norm = meta.get("price",0.0)/1000
    category_vec = enc.transform(np.array([meta.get("main_category","")]).reshape(1,-1))[0]
    
    # Combina tutto
    item_embeddings[asin] = np.concatenate([[rating_norm, timestamp_norm, price_norm], category_vec, text_emb])

# -----------------------------
# Preparazione reranking
# -----------------------------
user_recs = user_recs[user_recs['parent_asin'].isin(item_embeddings)]
embeddings = np.array([item_embeddings[item] for item in user_recs['parent_asin']])
scores = user_recs['score'].values

# -----------------------------
# Stampa TOP-10 originali
# -----------------------------
print("\n===== TOP 10 ORIGINAL ITEMS =====")
print(user_recs.sort_values("score", ascending=False).head(10)[["parent_asin","score"]]
      .rename(columns={"score":"original_score"})
      .to_string(index=False))

# -----------------------------
# Reranking per diversi valori di diversità
# -----------------------------
diversity_values = [0, 0.5, 1]  
reranked_results = {}

for d in diversity_values:
    reranked_results[d] = rerank_and_print(user_recs, embeddings, scores, diversity=d)
