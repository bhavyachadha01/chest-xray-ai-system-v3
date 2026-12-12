import argparse
import json
import random
import time
from pathlib import Path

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

parser = argparse.ArgumentParser()

parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--overwrite", action="store_true")

args = parser.parse_args()

if args.epochs != 5:
    raise ValueError(
        "This frozen OOF protocol requires exactly 5 epochs."
    )

# ============================================================
# PATHS
# ============================================================

OOF = ROOT / "research_v4/caption/oof_guidance"

TRAIN_CSV = OOF / f"fold_{args.fold}_train.csv"
HOLDOUT_CSV = OOF / f"fold_{args.fold}_holdout.csv"

MODEL_DIR = ROOT / "models/research_v4/oof_guidance"
RESULT_DIR = ROOT / "research_v4/results/oof_training"
PRED_DIR = OOF / "predictions"

for folder in [MODEL_DIR, RESULT_DIR, PRED_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RUN_NAME = (
    f"strict_oof_fold{args.fold}_"
    f"resnet50_weighted_bce_seed{args.seed}_ep5"
)

CHECKPOINT = MODEL_DIR / f"{RUN_NAME}.pth"
HISTORY = RESULT_DIR / f"{RUN_NAME}_history.csv"

PREDICTION = (
    PRED_DIR /
    f"fold_{args.fold}_predictions.csv"
)

if not args.overwrite:

    for path in [CHECKPOINT, HISTORY, PREDICTION]:

        if path.exists():
            raise FileExistsError(
                f"Existing file: {path}. "
                "Use --overwrite only after backing it up."
            )

# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

torch.set_num_threads(args.threads)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomRotation(5),
    transforms.ColorJitter(
        brightness=0.08,
        contrast=0.08
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ============================================================
# DATASET
# Holdout loader deliberately does not load label columns.
# ============================================================

class XRayDataset(Dataset):

    def __init__(self, csv_path, training=False):

        self.training = training

        columns = [
            "image_id",
            "report_file",
            "image_path"
        ]

        if training:
            columns += CLASSES

        self.df = pd.read_csv(
            csv_path,
            usecols=columns
        )

        for column in [
            "image_id",
            "report_file",
            "image_path"
        ]:
            self.df[column] = (
                self.df[column]
                .astype(str)
                .str.strip()
            )

        if self.df["image_id"].duplicated().any():
            raise ValueError("Duplicate image IDs.")

        if self.df["report_file"].isna().any():
            raise ValueError("Missing study IDs.")

        self.transform = (
            train_transform
            if training
            else eval_transform
        )

        if training:

            self.labels = self.df[
                CLASSES
            ].to_numpy(dtype=np.float32)

            if not np.isin(
                self.labels, [0, 1]
            ).all():
                raise ValueError("Invalid training labels.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = Path(row["image_path"])

        if not path.is_absolute():
            path = ROOT / path

        with Image.open(path) as image:
            image = self.transform(
                image.convert("RGB")
            )

        if self.training:

            label = torch.tensor(
                self.labels[index],
                dtype=torch.float32
            )

            return image, label

        return image

# ============================================================
# RESNET50 MODEL
# ============================================================

def build_model():

    model = models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASSES)
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    feature_parameters = []

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
        feature_parameters.append(parameter)

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    return model, feature_parameters, model.fc

# ============================================================
# LOAD FOLD PARTITIONS
# ============================================================

if not TRAIN_CSV.exists():
    raise FileNotFoundError(TRAIN_CSV)

if not HOLDOUT_CSV.exists():
    raise FileNotFoundError(HOLDOUT_CSV)

train_data = XRayDataset(
    TRAIN_CSV,
    training=True
)

# No disease labels are loaded from this file.
holdout_data = XRayDataset(
    HOLDOUT_CSV,
    training=False
)

train_studies = set(
    train_data.df["report_file"]
)

holdout_studies = set(
    holdout_data.df["report_file"]
)

train_images = set(
    train_data.df["image_id"]
)

holdout_images = set(
    holdout_data.df["image_id"]
)

if train_studies & holdout_studies:
    raise ValueError("Study leakage detected.")

if train_images & holdout_images:
    raise ValueError("Image leakage detected.")

# ============================================================
# TRAINING-ONLY CLASS WEIGHTS
# ============================================================

positives = train_data.labels.sum(axis=0)

negatives = (
    len(train_data) - positives
)

if (positives == 0).any():
    raise ValueError("Training class has zero positives.")

weights = np.clip(
    negatives / positives,
    1,
    30
)

pos_weight = torch.tensor(
    weights,
    dtype=torch.float32,
    device=device
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

train_loader = DataLoader(
    train_data,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(args.seed)
)

# ============================================================
# MODEL AND OPTIMIZER
# ============================================================

model, feature_parameters, head = build_model()

model = model.to(device)

optimizer = torch.optim.Adam([
    {
        "params": feature_parameters,
        "lr": 0.00002
    },
    {
        "params": head.parameters(),
        "lr": 0.0002
    }
])

print("=" * 80)
print("STRICT OOF TRAINING")
print("=" * 80)

print("Fold:", args.fold)
print("Architecture: ResNet50")
print("Loss: Weighted BCE")
print("Device:", device)
print("Training images:", len(train_data))
print("Training studies:", len(train_studies))
print("Held-out images:", len(holdout_data))
print("Held-out studies:", len(holdout_studies))
print("Image overlap: 0")
print("Study overlap: 0")
print("Fixed epochs:", args.epochs)

print("\nTraining class weights:")

for disease, weight in zip(CLASSES, weights):
    print(f"{disease:20s}: {weight:.4f}")

# ============================================================
# FIXED-EPOCH TRAINING
# NO HOLDOUT EVALUATION OR CHECKPOINT SELECTION
# ============================================================

history = []

for epoch in range(1, args.epochs + 1):

    start = time.time()

    model.train()

    for module in model.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm
        ):

            if not any(
                p.requires_grad
                for p in module.parameters()
            ):
                module.eval()

    total_loss = 0.0

    for batch, (images, labels) in enumerate(
        train_loader, 1
    ):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5
        )

        optimizer.step()

        total_loss += loss.item() * len(images)

        if batch % 50 == 0:
            print(
                f"Epoch {epoch}/{args.epochs} "
                f"Batch {batch}/{len(train_loader)} "
                f"Loss={loss.item():.4f}",
                flush=True
            )

    epoch_loss = total_loss / len(train_data)

    record = {
        "epoch": epoch,
        "train_loss": epoch_loss,
        "epoch_minutes": (
            time.time() - start
        ) / 60
    }

    history.append(record)

    pd.DataFrame(history).to_csv(
        HISTORY,
        index=False
    )

    print(json.dumps(record, indent=2))

# ============================================================
# SAVE FINAL FIXED-EPOCH MODEL
# ============================================================

torch.save({
    "epoch": args.epochs,
    "model_state_dict": model.state_dict(),
    "classes": CLASSES,
    "architecture": "resnet50",
    "loss": "weighted_bce",
    "sampling": "standard",
    "oof_fold": args.fold,
    "training_csv": str(TRAIN_CSV),
    "holdout_csv": str(HOLDOUT_CSV),
    "selection_method": "fixed_5_epochs_no_holdout_selection",
    "training_class_weights": weights.tolist(),
    "patient_level_independence_verified": False
}, CHECKPOINT)

print("\nFINAL CHECKPOINT SAVED:")
print(CHECKPOINT)

# ============================================================
# HELD-OUT INFERENCE
# No holdout labels are accessed.
# ============================================================

holdout_loader = DataLoader(
    holdout_data,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0
)

model.eval()

all_scores = []

with torch.inference_mode():

    for batch, images in enumerate(
        holdout_loader, 1
    ):

        images = images.to(device)

        probabilities = torch.sigmoid(
            model(images)
        )

        all_scores.append(
            probabilities.cpu().numpy()
        )

        if batch % 25 == 0:
            print(
                f"Prediction batch "
                f"{batch}/{len(holdout_loader)}"
            )

scores = np.concatenate(
    all_scores,
    axis=0
)

if scores.shape != (
    len(holdout_data),
    len(CLASSES)
):
    raise ValueError("Invalid prediction dimensions.")

if not np.isfinite(scores).all():
    raise ValueError("Non-finite predictions.")

# ============================================================
# PREDICTION FILE
# Support=1 means score availability, NOT disease presence.
# ============================================================

output = holdout_data.df[
    ["image_id", "report_file"]
].copy()

output["oof_fold"] = args.fold

for index, disease in enumerate(CLASSES):

    output[f"{disease}_score"] = scores[:, index]

    # All eight scores are available for every image.
    # This is an availability mask, not a predicted diagnosis.
    output[f"{disease}_support"] = 1

output["checkpoint"] = str(CHECKPOINT)

output["prediction_source"] = (
    f"strict_fixed_epoch_oof_fold_{args.fold}"
)

output.to_csv(
    PREDICTION,
    index=False
)

print("\n" + "=" * 80)
print("STRICT OOF FOLD COMPLETE")
print("=" * 80)

print("Fold:", args.fold)
print("Training images:", len(train_data))
print("Held-out predictions:", len(output))
print("Guidance dimensions:", len(CLASSES))
print("Held-out labels used: NO")
print("Held-out checkpoint selection: NO")
print("Study leakage: 0")
print("Image leakage: 0")

print("\nCheckpoint:", CHECKPOINT)
print("History:", HISTORY)
print("Predictions:", PREDICTION)

