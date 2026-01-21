import csv

# Percorsi dei file
csv_file = "data/raw/pureIDS_5core/Electronics.csv"
tsv_file = "data/converted2csv/Electronics.tsv"

# Apri il CSV in lettura e il TSV in scrittura
with open(csv_file, "r", encoding="utf-8") as f_in, \
     open(tsv_file, "w", newline="", encoding="utf-8") as f_out:

    reader = csv.reader(f_in, delimiter=',')   # CSV con virgole
    writer = csv.writer(f_out, delimiter='\t') # TSV con tab

    next(reader, None)  # salta la prima riga (header)

    for row in reader:
        writer.writerow(row)  # scrive la stessa riga ma separata da tab

print(f"✅ CSV converted to TSV (no header): {tsv_file}")
