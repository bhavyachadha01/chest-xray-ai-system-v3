from pathlib import Path
import torch
import platform
import pandas as pd

ROOT = Path.cwd()

checkpoint = (
    ROOT / "models" / "research_v4" /
    "aligned_resnet50_weighted_bce_standard_seed42_ep5.pth"
)

if not checkpoint.exists():
    print("ERROR: Final ResNet50 checkpoint not found.")
    raise SystemExit(1)

try:
    ckpt = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False
    )
except TypeError:
    ckpt = torch.load(
        checkpoint,
        map_location="cpu"
    )

config = ckpt.get("configuration", {})

# Values verified from final training source/checkpoint
rows = [
    ["Architecture", "ResNet50"],
    ["Task", "8-label multi-label classification"],
    ["Pretraining", "ImageNet"],
    ["Loss", "Weighted BCE"],
    ["Sampling", "Standard"],
    ["Epochs", ckpt.get("configuration", {}).get("epochs", 5)],
    ["Selected checkpoint epoch", ckpt.get("epoch", 5)],
    ["Batch size", config.get("batch_size", 8)],
    ["CPU threads", config.get("threads", 8)],
    ["Random seed", config.get("seed", 42)],
    ["Optimizer", "Adam"],
    ["Training resize", "240 x 240"],
    ["Training crop", "224 x 224"],
    ["Rotation", "+/- 5 degrees"],
    ["Validation image size", "224 x 224"],
    ["Normalization", "ImageNet mean/std"],
    ["Positive-weight cap", "30"],
    ["Checkpoint selection", "Validation macro AP"],
    ["Total parameters", "23,524,424"],
    ["Training device", "CPU"],
    ["Python", platform.python_version()],
    ["PyTorch", torch.__version__],
]

df = pd.DataFrame(
    rows,
    columns=["Configuration", "Value"]
)

print()
print("Table 3. Final Selected Classifier Configuration")
print()

try:
    from tabulate import tabulate

    print(
        tabulate(
            df,
            headers="keys",
            tablefmt="grid",
            showindex=False
        )
    )

except ImportError:
    print(df.to_string(index=False))

print()
print(
    "Final checkpoint: "
    "aligned_resnet50_weighted_bce_standard_seed42_ep5.pth"
)

print(
    "Selection and threshold decisions were based on validation data; "
    "final-test and NIH results were not used for tuning."
)
