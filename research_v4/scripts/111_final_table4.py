import pandas as pd

data = [
    ["DenseNet121",     0.2960, 0.7730, 0.2832],
    ["ResNet50",        0.4548, 0.7030, 0.2657],
    ["EfficientNet-B0", 0.2757, 0.6974, 0.2502],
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
print("Table 4. Classifier Architecture Comparison")
print()

try:
    from tabulate import tabulate

    print(
        tabulate(
            df,
            headers="keys",
            tablefmt="grid",
            showindex=False,
            floatfmt=".4f"
        )
    )

except ImportError:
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
print("Protocol: Weighted BCE | Standard sampling | Seed 42 | 5 epochs")
print("Evaluation population: Validation set")
print("Final-test and external NIH results were not used for model selection.")
