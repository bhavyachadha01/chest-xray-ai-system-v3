import pandas as pd

a = pd.read_csv("results/generated_reports/test_predictions.csv")

s = set(a["image_id"].astype(str).str.strip())

print("Caption images:", len(a))

files = [
    "processed/train.csv",
    "processed/val.csv",
    "processed/test.csv",
    "processed/classifier_test.csv",
    "processed/classifier_v3_test.csv"
]

for f in files:
    d = pd.read_csv(f)
    ids = set(d["image_id"].astype(str).str.strip())
    print(f, "Matching images:", len(s & ids))

print("\nBLEU AND ROUGE RESULTS")
print(a[["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l"]].mean())

print("\nCAPTION REPETITION ANALYSIS")
print("Total captions:", len(a))
print("Unique captions:", a["generated_impression"].nunique())
print(a["generated_impression"].value_counts().head(10))
