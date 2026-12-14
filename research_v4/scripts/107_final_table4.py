import pandas as pd

print()
print("=" * 82)
print("TABLE 4 — CLASSIFIER ARCHITECTURE COMPARISON")
print("Matched Validation Evaluation")
print("=" * 82)

data = [
    ["DenseNet121",      0.2960, 0.7730, 0.2832],
    ["ResNet50",         0.4548, 0.7030, 0.2657],
    ["EfficientNet-B0",  0.2757, 0.6974, 0.2502],
]

df = pd.DataFrame(
    data,
    columns=[
        "Architecture",
        "Macro F1",
        "Macro AUROC",
        "Macro AP"
    ]
)

print()
print(
    df.to_string(
        index=False,
        formatters={
            "Macro F1": "{:.4f}".format,
            "Macro AUROC": "{:.4f}".format,
            "Macro AP": "{:.4f}".format,
        }
    )
)

print()
print("-" * 82)
print("Common protocol : Weighted BCE | Standard sampling | Seed 42 | 5 epochs")
print("Evaluation      : Validation data only")
print("Final test used : NO")
print("External used   : NO")
print("=" * 82)
