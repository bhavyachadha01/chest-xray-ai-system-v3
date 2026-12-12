import pandas as pd
from collections import Counter

df = pd.read_csv("processed/reports.csv")

counter = Counter()

for value in df["labels"].dropna():
    labels = {
        label.strip().lower()
        for label in str(value).split("|")
        if label.strip()
    }
    counter.update(labels)

print("\nIU X-RAY DISEASE / FINDING LABELS")
print("=" * 50)
print("Total unique labels:", len(counter))

for disease, count in counter.most_common():
    print(f"{disease:<40} {count}")

result = pd.DataFrame(
    counter.most_common(),
    columns=["disease_or_finding", "image_report_rows"]
)

result.to_csv(
    "processed/disease_counts.csv",
    index=False
)

print("\nSaved: processed/disease_counts.csv")
