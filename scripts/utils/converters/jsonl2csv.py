import json
import csv

jsonl_file = "data/raw/metadata_5core/Electronics.jsonl"
tsv_file = "data/converted2csv/Electronics_meta.tsv"

# Primo passaggio: trova tutte le chiavi
all_keys = set()
with open(jsonl_file, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line.strip())
        all_keys.update(data.keys())

headers = list(all_keys)

# Funzione per trasformare valori complessi in stringa
def stringify(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value

# Scrivi il TSV senza header
with open(tsv_file, "w", newline="", encoding="utf-8") as tsvfile:
    writer = csv.DictWriter(tsvfile, fieldnames=headers, delimiter="\t")
    
    # NON scrivere header
    # writer.writeheader()

    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line.strip())
            row = {k: stringify(data.get(k, "")) for k in headers}
            writer.writerow(row)

print(f"✅ Converted file (no headers): {tsv_file}")
