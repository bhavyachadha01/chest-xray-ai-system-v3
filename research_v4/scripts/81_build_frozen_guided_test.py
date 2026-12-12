from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]

CLASSES = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "opacity",
    "pneumothorax",
    "pleural_effusion",
    "nodule",
    "scarring"
]

CHECKPOINT = (
    ROOT /
    "models/research_v4/"
    "aligned_resnet50_weighted_bce_standard_seed42_ep5.pth"
)

INPUT = (
    ROOT /
    "research_v4/caption/data/transformer_test.csv"
)

THRESHOLD_FILE = (
    ROOT /
    "research_v4/results/aligned_guidance_thresholds.json"
)

OUTPUT = (
    ROOT /
    "research_v4/caption/guided_v2/"
    "guided_transformer_test.csv"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(8)

# ============================================================
# LOAD THRESHOLDS
# ============================================================

with open(
    THRESHOLD_FILE,
    encoding="utf-8"
) as f:
    threshold_config = json.load(f)

thresholds = threshold_config["thresholds"]

# ============================================================
# DATA
# ============================================================

df = pd.read_csv(INPUT)

if len(df) != 736:
    raise ValueError(
        f"Expected 736 test images, got {len(df)}"
    )

if df["image_id"].duplicated().any():
    raise ValueError("Duplicate validation image IDs.")

required = [
    "image_id",
    "report_file",
    "image_path"
]

for column in required:
    if column not in df.columns:
        raise ValueError(
            f"Missing column: {column}"
        )

# ============================================================
# IMAGE PIPELINE
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

class ValidationDataset(Dataset):

    def __init__(self, frame):
        self.df = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = Path(
            str(row["image_path"])
        )

        if not path.is_absolute():
            path = ROOT / path

        if not path.exists():
            raise FileNotFoundError(path)

        with Image.open(path) as image:

            image = transform(
                image.convert("RGB")
            )

        return image

# ============================================================
# LOAD FROZEN CLASSIFIER
# ============================================================

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

if checkpoint["architecture"].lower() != "resnet50":
    raise ValueError(
        "Expected aligned ResNet50 checkpoint."
    )

if checkpoint["classes"] != CLASSES:
    raise ValueError(
        "Classifier class order mismatch."
    )

model = models.resnet50(
    weights=None
)

model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASSES)
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(device)
model.eval()

dataset = ValidationDataset(df)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

# ============================================================
# INFERENCE
# ============================================================

all_scores = []

with torch.inference_mode():

    for batch, images in enumerate(
        loader,
        start=1
    ):

        images = images.to(device)

        scores = torch.sigmoid(
            model(images)
        )

        all_scores.append(
            scores.cpu().numpy()
        )

        if batch % 20 == 0:
            print(
                f"Batch {batch}/{len(loader)}",
                flush=True
            )

scores = np.concatenate(
    all_scores,
    axis=0
)

if scores.shape != (736, 8):
    raise ValueError(
        f"Unexpected score shape: {scores.shape}"
    )

if not np.isfinite(scores).all():
    raise ValueError(
        "Non-finite classifier scores."
    )

# ============================================================
# ADD GUIDANCE
# ============================================================

output = df.copy()

for index, disease in enumerate(CLASSES):

    score_column = (
        f"{disease}_score"
    )

    support_column = (
        f"{disease}_support"
    )

    output[score_column] = (
        scores[:, index]
    )

    threshold = thresholds[disease]

    if threshold is None:

        # Validation support insufficient:
        # classifier guidance abstains.
        output[support_column] = 0

    else:

        output[support_column] = (
            scores[:, index]
            >= float(threshold)
        ).astype(int)

# ============================================================
# VERIFY NO GT GUIDANCE
# ============================================================

for disease in CLASSES:

    if f"{disease}_score" not in output.columns:
        raise ValueError(
            f"Missing score: {disease}"
        )

    if f"{disease}_support" not in output.columns:
        raise ValueError(
            f"Missing support: {disease}"
        )

# ============================================================
# SAVE
# ============================================================

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

output.to_csv(
    OUTPUT,
    index=False
)

print("=" * 80)
print("FROZEN GUIDED TEST DATA COMPLETE")
print("=" * 80)

print("Images:", len(output))
print(
    "Studies:",
    output["report_file"].nunique()
)
print(
    "Guidance score shape:",
    scores.shape
)

print("\nSUPPORT COUNTS")

for disease in CLASSES:

    print(
        f"{disease:20s}: "
        f"{int(output[f'{disease}_support'].sum())}"
    )

print("\nSaved:")
print(OUTPUT)

print("\nGround-truth disease labels were NOT supplied as guidance.")
print("Classifier probabilities came from the aligned ResNet50.")
print("Support masks use validation-derived experimental thresholds.")
print("FINAL TEST SET ACCESSED UNDER FROZEN CONFIGURATION.")

