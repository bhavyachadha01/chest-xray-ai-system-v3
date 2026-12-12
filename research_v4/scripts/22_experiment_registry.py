from pathlib import Path
import pandas as pd

output = Path("research_v4/results")

experiments = [
    ["C1", "DenseNet121", "Weighted BCE", "Standard"],
    ["C2", "DenseNet121", "Focal Loss", "Standard"],
    ["C3", "DenseNet121", "Asymmetric Loss", "Standard"],
    ["C4", "DenseNet121", "BCE", "Balanced"],
    ["C5", "ResNet50", "Weighted BCE", "Standard"],
    ["C6", "EfficientNet-B0", "Weighted BCE", "Standard"],
    ["C7", "DenseNet121", "BCE", "Standard"],
    ["C8", "ViT", "To be defined", "Optional"],
    ["R1", "DenseNet121 + LSTM", "Cross Entropy", "Standard"],
    ["R2", "DenseNet121 + Attention LSTM", "Cross Entropy", "Standard"],
    ["R3", "DenseNet121 + Transformer", "Cross Entropy", "Standard"],
    ["R4", "Classifier-Guided Transformer", "Cross Entropy", "Standard"]
]

df = pd.DataFrame(
    experiments,
    columns=[
        "experiment_id",
        "architecture",
        "loss",
        "sampling"
    ]
)

df["status"] = "pending_verification"

df.loc[
    df["experiment_id"] == "C2",
    "status"
] = "training_started"

df.loc[
    df["experiment_id"].isin(["R1", "R2"]),
    "status"
] = "historical_model_trained"

df["selection_split"] = "validation"

df.to_csv(
    output / "experiment_registry.csv",
    index=False
)

print(df.to_string(index=False))
print("\nPARALLEL TASK 12 COMPLETE")
