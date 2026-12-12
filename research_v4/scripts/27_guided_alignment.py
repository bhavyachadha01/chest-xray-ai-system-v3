import pandas as pd
from pathlib import Path

for split in ["train", "val", "test"]:

    a = pd.read_csv(
        f"research_v4/caption/data/transformer_{split}.csv"
    )

    b = pd.read_csv(
        f"processed/classifier_v3_{split}.csv"
    )

    print("\nSPLIT:", split)

    for column in ["image_id", "report_file"]:

        x = set(a[column].astype(str).str.strip())
        y = set(b[column].astype(str).str.strip())

        print(column, "overlap:", len(x & y))

        print("Caption examples:", a[column].head(3).tolist())
        print("Classifier examples:", b[column].head(3).tolist())

    for other in ["train", "val", "test"]:

        c = pd.read_csv(
            f"processed/classifier_v3_{other}.csv"
        )

        overlap = (
            set(a["image_id"].astype(str).str.strip())
            & set(c["image_id"].astype(str).str.strip())
        )

        print(
            f"Caption {split} vs classifier {other}:",
            len(overlap)
        )

print("\nALIGNMENT AUDIT COMPLETE")
