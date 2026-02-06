from pathlib import Path
import pandas as pd
import numpy as np

# ---------------- CONFIGURATION ----------------
SAMPLE_PER_QUARTILE = 150
SAMPLE_RANDOM_SEED = 42

INPUT_FILE = Path("data/recommendations/user_item_ratings_train.tsv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "user_quartiles.tsv"
SAMPLED_OUTPUT_FILE = OUTPUT_DIR / "user_quartiles_sampled.tsv"
SAMPLED_QUARTILE_OUTPUT_TEMPLATE = OUTPUT_DIR / "user_quartiles_sampled_q{quartile}.tsv"
# ------------------------------------------------

def main():
    print("📂 Loading train TSV for user counts...")
    if not INPUT_FILE.exists():
        print(f"⚠️ Input file not found: {INPUT_FILE}")
        return

    df = pd.read_csv(
        INPUT_FILE,
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating"],
        usecols=[0],
    )
    user_counts = df["user_id"].value_counts().astype(int)
    print(f"✅ Total unique users in train: {len(user_counts)}")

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

        # Save one file per quartile for sampled users
        for quartile in range(1, 5):
            q_df = sampled_users_df[sampled_users_df["quartile"] == quartile]
            q_path = Path(str(SAMPLED_QUARTILE_OUTPUT_TEMPLATE).format(quartile=quartile))
            q_df.to_csv(q_path, sep="\t", index=False)
            print(f"💾 Sampled quartile {quartile} users saved to {q_path}")

if __name__ == "__main__":
    main()
