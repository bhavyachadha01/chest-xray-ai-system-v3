import pandas as pd
from pathlib import Path

root = Path("research_v4/caption/aligned_classifier")

train = pd.read_csv(root / "aligned_classifier_train.csv")
val   = pd.read_csv(root / "aligned_classifier_val.csv")
test  = pd.read_csv(root / "aligned_classifier_test.csv")

for a_name, a, b_name, b in [
    ("train", train, "val", val),
    ("train", train, "test", test),
    ("val", val, "test", test),
]:
    print("\n", "=" * 70)
    print(a_name, "vs", b_name)

    for col in ["image_id", "report_file"]:
        overlap = sorted(
            set(a[col].astype(str)) &
            set(b[col].astype(str))
        )

        print(f"{col} overlap:", len(overlap))

        if overlap:
            print("Examples:", overlap[:20])
