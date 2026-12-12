import sys
from pathlib import Path
import pandas as pd
import numpy as np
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

CHECKPOINT = ROOT / "models/research_v4/aligned_resnet50_weighted_bce_standard_seed42_ep5.pth"

INPUT = ROOT / "research_v4/caption/aligned_classifier/aligned_classifier_val.csv"

OUTPUT = ROOT / "research_v4/caption/guided_v2/aligned_val_guidance.csv"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(8)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

class Dataset_(Dataset):

    def __init__(self):

        self.df = pd.read_csv(INPUT)

        if self.df["image_id"].duplicated().any():
            raise ValueError("Duplicate image IDs.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):

        row = self.df.iloc[i]

        path = Path(row["image_path"])

        if not path.is_absolute():
            path = ROOT / path

        with Image.open(path) as image:
            image = transform(
                image.convert("RGB")
            )

        return image

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

if checkpoint["architecture"].lower() != "resnet50":
    raise ValueError("Expected ResNet50 checkpoint.")

model = models.resnet50(weights=None)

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

dataset = Dataset_()

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

scores = []

with torch.inference_mode():

    for images in loader:

        images = images.to(device)

        probabilities = torch.sigmoid(
            model(images)
        )

        scores.append(
            probabilities.cpu().numpy()
        )

scores = np.concatenate(scores)

if scores.shape != (len(dataset), 8):
    raise ValueError("Invalid guidance dimensions.")

if not np.isfinite(scores).all():
    raise ValueError("Non-finite guidance scores.")

output = dataset.df[
    ["image_id", "report_file"]
].copy()

for i, disease in enumerate(CLASSES):
    output[f"{disease}_score"] = scores[:, i]

output.to_csv(
    OUTPUT,
    index=False
)

print("=" * 70)
print("ALIGNED VALIDATION GUIDANCE COMPLETE")
print("=" * 70)

print("Images:", len(output))
print("Guidance dimensions:", 8)
print("Checkpoint:", CHECKPOINT)
print("Output:", OUTPUT)

print("\nGround-truth labels were NOT supplied to the model.")
print("Test set was NOT accessed.")
