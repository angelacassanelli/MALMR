import jsonlines
from pathlib import Path

folders = [
    "data/raw/reviews_5core",
    "data/raw/metadata_5core",
    "data/raw/pureIDS_5core"
]

for folder in folders:
    print(f"\n=== Folder: {folder} ===")
    folder_path = Path(folder)
    for file_path in folder_path.glob("*.*"):
        total_asins = 0
        suffix = file_path.suffix.lower()
        
        if suffix in [".jsonl"]:
            with jsonlines.open(file_path) as reader:
                for obj in reader:
                    if obj.get("parent_asin"):
                        total_asins += 1
        elif suffix in [".csv"]:
            import pandas as pd
            df = pd.read_csv(file_path, usecols=["parent_asin"])
            total_asins = df.shape[0]
        
        print(f"{file_path.name}: {total_asins} parent_asin")
