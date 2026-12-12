
from pathlib import Path
import pandas as pd

INPUT = Path("processed/train.csv")
OUTPUT = Path("processed/missing_label_review.csv")

TERMS = [
    "mildly enlarged",
    "hyperinflated",
    "hyperexpanded",
    "emphysematous",
    "small pneumothorax",
    "moderate effusion",
    "subsegmental atelectasis",
    "pulmonary nodule",
    "bibasilar opacities"
]


def main():

    df = pd.read_csv(INPUT)

    # Only reports without extracted labels
    missing = df[df["labels"].isna()].copy()

    pattern = "|".join(TERMS)

    candidates = missing[
        missing["report"].str.contains(
            pattern,
            case=False,
            na=False,
            regex=True
        )
    ].copy()

    # One report/study per row for review
    candidates = candidates.drop_duplicates(
        subset=["report_file"]
    )

    candidates["reviewed_finding"] = ""
    candidates["review_status"] = "needs_review"

    candidates[
        [
            "report_file",
            "image_id",
            "report",
            "reviewed_finding",
            "review_status"
        ]
    ].to_csv(
        OUTPUT,
        index=False
    )

    print("Studies requiring review:", len(candidates))
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()

