from pathlib import Path
import pandas as pd
import numpy as np

# ---------------- CONFIGURATION ----------------
SAMPLE_PER_QUARTILE = 25
SAMPLE_RANDOM_SEED = 42

INPUT_DIR = Path("data/raw/pureIDS_5core")                      # folder containing CSV files
RECOMMENDATIONS_FILE = Path("data/recommendations/ItemKNN.tsv") # file with 61k users
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "users_per_quartile.tsv"
SAMPLED_OUTPUT_FILE = OUTPUT_DIR / "users_per_quartile_sampled.tsv"
# ------------------------------------------------

def main():
    print("📂 Loading recommendations file to get subset of users...")

    # Load the user subset from recommendations (no header)
    rec_df = pd.read_csv(RECOMMENDATIONS_FILE, sep="\t", header=None, usecols=[0])
    rec_df.columns = ['user_id']  # assign a column name manually
    subset_users = set(rec_df['user_id'].unique())
    print(f"✅ Users in recommendation subset: {len(subset_users)}")

    print("📂 Loading CSV files for rating counts...")
    all_files = list(INPUT_DIR.glob("*.csv"))
    if not all_files:
        print("⚠️ No CSV files found in INPUT_DIR!")
        return

    user_counts = pd.Series(dtype=int)

    # Aggregate rating counts per user across all files, but only for subset
    for file in all_files:
        print(f"📝 Processing {file.name}...")
        df = pd.read_csv(file)
        df = df[df['user_id'].isin(subset_users)]  # filter only subset users
        counts = df['user_id'].value_counts()
        user_counts = user_counts.add(counts, fill_value=0)

    user_counts = user_counts.astype(int)
    print(f"✅ Total unique users with ratings in subset: {len(user_counts)}")

    # Sort users by number of ratings (descending)
    sorted_users = user_counts.sort_values(ascending=False)

    # Split users into 4 quartiles (most active = quartile 1)
    quartiles = np.array_split(sorted_users.index, 4)

    # Prepare final DataFrame
    sampled_data = []
    for i, quartile_users in enumerate(quartiles, 1):
        for user in quartile_users:
            sampled_data.append({
                "user_id": user,
                "quartile": i,
                "num_ratings": user_counts[user]
            })
        print(f"📊 Quartile {i} (1=most active): {len(quartile_users)} users")

    sampled_df = pd.DataFrame(sampled_data)

    # Save to TSV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sampled_df.to_csv(OUTPUT_FILE, sep="\t", index=False)
    print(f"💾 Users with quartile info saved to {OUTPUT_FILE}")

    # Sample N users per quartile (fixed seed for reproducibility)
    sampled_rows = []
    for quartile in range(1, 5):
        q_df = sampled_df[sampled_df["quartile"] == quartile]
        n = min(SAMPLE_PER_QUARTILE, len(q_df))
        if n == 0:
            print(f"⚠️ Quartile {quartile} is empty, skipping sample")
            continue
        q_sample = q_df.sample(n=n, random_state=SAMPLE_RANDOM_SEED + quartile)
        sampled_rows.append(q_sample)
        print(f"🎯 Sampled {n} users from quartile {quartile}")

    if sampled_rows:
        sampled_users_df = pd.concat(sampled_rows, ignore_index=True)
        sampled_users_df.to_csv(SAMPLED_OUTPUT_FILE, sep="\t", index=False)
        print(f"💾 Sampled users saved to {SAMPLED_OUTPUT_FILE}")

if __name__ == "__main__":
    main()
