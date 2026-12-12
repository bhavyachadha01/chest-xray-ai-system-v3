import pandas as pd
from pathlib import Path

for split in ["train", "val", "test"]:

    df = pd.read_csv(f"processed/{split}.csv")

    print("\nSPLIT:", split)
    print("Images:", len(df))
    print("Columns:", df.columns.tolist())

    for col in ["findings", "impression", "report"]:

        if col in df.columns:

            text = df[col].fillna("").astype(str)
            valid = text.str.strip().ne("")

            print(f"\n{col}:")
            print("Available:", valid.sum())
            print("Missing:", (~valid).sum())
            print("Mean words:", text[valid].str.split().str.len().mean())

            print("Examples:")
            print(text[valid].head(2).to_string(index=False))

print("\nEXISTING TRAINING CONFIGURATION")

for filename in [
    "src/dataset.py",
    "src/train.py",
    "src/train_attention.py"
]:

    path = Path(filename)

    if not path.exists():
        print("Missing:", filename)
        continue

    print("\nFILE:", filename)

    for number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):

        if any(term in line.lower() for term in [
            "impression",
            "report",
            "max_length",
            "max_len",
            "tokenize",
            "csv_path",
            "vocab",
            "crossentropyloss"
        ]):
            print(f"{number}: {line}")

print("\nDATA AUDIT COMPLETE")
