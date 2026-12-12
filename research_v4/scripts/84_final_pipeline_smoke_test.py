import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.predict_disease import (
    predict_diseases,
    CLASSES
)

from src.predict_guided_report import (
    generate_guided_report
)

IMAGE = "data/images/CXR1_1_IM-0001-3001.png"

results = predict_diseases(IMAGE)

by_name = {
    r["finding"]: r
    for r in results
}

scores = [
    by_name[d]["probability"]
    for d in CLASSES
]

support = [
    int(
        by_name[d]["above_threshold"]
        and not by_name[d]["low_support"]
    )
    for d in CLASSES
]

print("=" * 70)
print("FINAL FROZEN PIPELINE SMOKE TEST")
print("=" * 70)

for disease, score, mask in zip(
    CLASSES,
    scores,
    support
):
    print(
        f"{disease:20s} "
        f"score={score:.4f} "
        f"support={mask}"
    )

report = generate_guided_report(
    IMAGE,
    scores,
    support,
    threads=2
)

print("\nR4 GENERATED IMPRESSION")
print("-" * 70)
print(report)
print("-" * 70)

