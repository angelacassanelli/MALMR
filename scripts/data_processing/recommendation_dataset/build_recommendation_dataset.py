"""
Questo script processa più dataset di recensioni Amazon (uno per categoria) per creare:

1. Un dataset globale contenente solo gli utenti comuni a tutte le categorie, 
   con tutte le loro recensioni (user_id, item_id, rating).

2. Un file con le sequenze di interazioni per ogni utente:
   - Prima colonna: user_id
   - Seconda colonna: lista di item ordinati per timestamp crescente
   - Terza colonna: lista dei rating corrispondenti, nello stesso ordine
   Esempio di riga: 
       user1    [item1, item2, item3]    [5, 3, 4]

3. Una matrice sparsa user–item:
   - Righe = utenti (user_code)
   - Colonne = item (item_code)
   - Celle = rating assegnato
   Questa matrice è salvata in formato compatto `.npz` per risparmiare memoria.

4. File di mapping per tradurre i codici numerici in ID originali:
   - user_mapping.tsv → user_code ↔ user_id
   - item_mapping.tsv → item_code ↔ parent_asin

Il flusso dello script è il seguente:

- Carica tutti i file CSV delle categorie
- Trova gli utenti presenti in tutte le categorie
- Filtra i dataset per mantenere solo questi utenti comuni
- Concatena tutti i dataset in un unico DataFrame globale
- Ordina per user_id e timestamp
- Crea le sequenze di item e rating per ciascun utente
- Costruisce la matrice sparsa user–item
- Salva i file di output in ./data/processed

Outputs principali:
- user_item_ratings.tsv → dataset globale con solo utenti comuni
- user_item_sequences.tsv → sequenze di item e rating per utente
- user_item_matrix.npz → matrice sparsa user–item
- user_mapping.tsv → mapping user_code ↔ user_id
- item_mapping.tsv → mapping item_code ↔ parent_asin
"""

import os
import pandas as pd
from functools import reduce
from tqdm import tqdm
from scipy.sparse import csr_matrix, save_npz

# === Paths ===
DATA_DIR = "scripts/data_processing/data/raw/pureIDs_5core"
OUTPUT_DIR = "scripts/data_processing/data/processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Define categories ===
categories = [
    "Home_and_Kitchen",
    "Clothing_Shoes_and_Jewelry",
    "Health_and_Household",
    "Electronics",
    "Tools_and_Home_Improvement",
    "Patio_Lawn_and_Garden"
]

# === Step 1. Load all datasets with progress bar ===
dfs = []
for cat in tqdm(categories, desc="Loading categories"):
    path = os.path.join(DATA_DIR, f"{cat}.csv")
    df = pd.read_csv(path)
    dfs.append(df)

# === Step 2. Find users that exist in all categories ===
common_users = reduce(lambda x, y: x & y, [set(df["user_id"]) for df in dfs])
print(f"✅ Common users found: {len(common_users)}")

# === Step 3. Keep only common users ===
dfs = [df[df["user_id"].isin(common_users)] for df in dfs]

# === Step 4. Merge all categories into a single global dataset ===
common_users_df = pd.concat(dfs, ignore_index=True)
common_users_df = common_users_df.sort_values(["user_id", "timestamp"])

# === Step 4b. Convert user_id and parent_asin to categorical codes (una sola volta) ===
common_users_df['user_id'] = common_users_df['user_id'].astype('category')
common_users_df['parent_asin'] = common_users_df['parent_asin'].astype('category')
common_users_df['user_code'] = common_users_df['user_id'].cat.codes
common_users_df['item_code'] = common_users_df['parent_asin'].cat.codes

# === Step 5. Save global dataset (ratings) ===
user_item_ratings_df = common_users_df[["user_id", "parent_asin", "rating"]].copy()
user_item_ratings_path = os.path.join(OUTPUT_DIR, "user_item_ratings.tsv")
user_item_ratings_df.to_csv(user_item_ratings_path, sep="\t", index=False)
print(f"💾 Saved global dataset: {user_item_ratings_path}")

# === Step 6. Create global item sequences AND corresponding ratings ===
user_item_sequences = []
for user, x in common_users_df.groupby("user_id", observed=True):
    x_sorted = x.sort_values("timestamp")
    user_item_sequences.append({
        "user_id": user,
        "items": "[" + ", ".join(x_sorted["parent_asin"]) + "]",
        "ratings": "[" + ", ".join(map(str, x_sorted["rating"])) + "]"
    })
user_item_sequences = pd.DataFrame(user_item_sequences)

# === Step 7. Save global item sequences with ratings ===
sequences_path = os.path.join(OUTPUT_DIR, "user_item_sequences.tsv")
user_item_sequences.to_csv(sequences_path, sep="\t", index=False)
print(f"💾 Saved user-item sequences with ratings (list format): {sequences_path}")

# === Step 8. Create sparse user–item matrix ===
user_item_sparse = csr_matrix(
    (common_users_df['rating'].astype('float32'),
     (common_users_df['user_code'], common_users_df['item_code']))
)

matrix_path = os.path.join(OUTPUT_DIR, "user_item_matrix.npz")
save_npz(matrix_path, user_item_sparse)
print(f"💾 Saved sparse user–item matrix: {matrix_path}")

# === Step 9. Save mappings from codes to original IDs ===
user_mapping = pd.DataFrame({
    "user_id": common_users_df['user_id'].cat.categories,
    "user_code": range(len(common_users_df['user_id'].cat.categories))
})
user_mapping.to_csv(os.path.join(OUTPUT_DIR, "user_mapping.tsv"), sep="\t", index=False)

item_mapping = pd.DataFrame({
    "parent_asin": common_users_df['parent_asin'].cat.categories,
    "item_code": range(len(common_users_df['parent_asin'].cat.categories))
})
item_mapping.to_csv(os.path.join(OUTPUT_DIR, "item_mapping.tsv"), sep="\t", index=False)

# === Step 10. Print final statistics ===
num_users = common_users_df["user_id"].nunique()
num_items = common_users_df["parent_asin"].nunique()
num_ratings = len(common_users_df)

print("\n📊 Dataset statistics:")
print(f"- Total users (with sequences): {len(user_item_sequences)}")
print(f"- Total ratings/interactions: {num_ratings}")
print(f"- Unique users: {num_users}")
print(f"- Unique items: {num_items}")

print("\n✅ Script execution completed successfully!")
