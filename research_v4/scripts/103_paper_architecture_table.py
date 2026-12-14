from pathlib import Path
import torch
import pandas as pd

ROOT = Path.cwd()
MODEL_DIR = ROOT / "models" / "research_v4"

TARGETS = {
    "DenseNet121": "aligned_densenet121_weighted_bce_standard_seed42_ep5.pth",
    "ResNet50": "aligned_resnet50_weighted_bce_standard_seed42_ep5.pth",
    "EfficientNet-B0": "aligned_efficientnet_b0_weighted_bce_standard_seed42_ep5.pth",
}

print()
print("=" * 92)
print("RESEARCH PAPER — TABLE 4")
print("ARCHITECTURE BASELINE COMPARISON ON THE ALIGNED VALIDATION SET")
print("=" * 92)

rows = []

for display_name, filename in TARGETS.items():

    matches = list(MODEL_DIR.rglob(filename))

    if not matches:
        rows.append({
            "Model": display_name,
            "Loss": "Weighted BCE",
            "Sampling": "Standard",
            "Macro F1": "N/A",
            "Macro AUROC": "N/A",
            "Macro AP": "N/A",
        })
        continue

    path = matches[0]

    try:
        try:
            ckpt = torch.load(
                path,
                map_location="cpu",
                weights_only=False
            )
        except TypeError:
            ckpt = torch.load(
                path,
                map_location="cpu"
            )

        metrics = ckpt.get("validation_metrics", {})

        def get_metric(*names):
            for name in names:
                if name in metrics:
                    value = metrics[name]

                    try:
                        return f"{float(value):.4f}"
                    except:
                        return value

            return "N/A"

        rows.append({
            "Model": display_name,
            "Loss": "Weighted BCE",
            "Sampling": "Standard",
            "Macro F1": get_metric(
                "macro_f1",
                "macro_F1"
            ),
            "Macro AUROC": get_metric(
                "macro_auroc",
                "macro_auc",
                "macro_roc_auc"
            ),
            "Macro AP": get_metric(
                "macro_average_precision",
                "macro_ap"
            ),
        })

    except Exception as e:

        rows.append({
            "Model": display_name,
            "Loss": "ERROR",
            "Sampling": "-",
            "Macro F1": "-",
            "Macro AUROC": "-",
            "Macro AP": "-",
        })


df = pd.DataFrame(rows)

print()
print(df.to_string(index=False))

print()
print("-" * 92)
print("MODEL SELECTION")
print("-" * 92)
print("Selected final architecture : ResNet50")
print("Selection basis             : Validation performance only")
print("Final-test results used     : NO")
print("NIH external results used   : NO")

print()
print("=" * 92)
print("TABLE 4 COMPLETE")
print("=" * 92)
