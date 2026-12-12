import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import average_precision_score, roc_auc_score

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

TRAIN_CSV = ROOT / "research_v4/caption/aligned_classifier/aligned_classifier_train.csv"
VAL_CSV = ROOT / "research_v4/caption/aligned_classifier/aligned_classifier_val.csv"

MODEL_DIR = ROOT / "models/research_v4"
RESULT_DIR = ROOT / "research_v4/results/training"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--backbone",
    choices=["densenet121", "resnet50", "efficientnet_b0"],
    default="densenet121"
)

parser.add_argument(
    "--loss",
    choices=["weighted_bce", "focal", "asymmetric", "bce"],
    default="focal"
)

parser.add_argument(
    "--sampling",
    choices=["standard", "balanced"],
    default="standard"
)

parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()

RUN_NAME = (
    f"aligned_{args.backbone}_{args.loss}_{args.sampling}"
    f"_seed{args.seed}_ep{args.epochs}"
)

MODEL_PATH = MODEL_DIR / f"{RUN_NAME}.pth"
HISTORY_PATH = RESULT_DIR / f"{RUN_NAME}_history.csv"

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.set_num_threads(args.threads)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# IMAGE PREPROCESSING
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

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ============================================================
# DATASET
# ============================================================

class XRayDataset(Dataset):

    def __init__(self, csv_path, transform):

        self.df = pd.read_csv(csv_path)
        self.transform = transform

        self.labels = self.df[CLASSES].to_numpy(
            dtype=np.float32
        )

        if not np.isin(self.labels, [0, 1]).all():
            raise ValueError("Invalid dataset labels.")

        if self.df["report_file"].isna().any():
            raise ValueError("Missing study IDs.")

        if self.df["image_id"].isna().any():
            raise ValueError("Missing image IDs.")

        if self.df["image_id"].duplicated().any():
            raise ValueError("Duplicate image IDs.")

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

        labels = torch.tensor(
            self.labels[index],
            dtype=torch.float32
        )

        return image, labels

# ============================================================
# FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()

        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):

        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        probabilities = torch.sigmoid(logits)

        pt = (
            probabilities * targets
            + (1 - probabilities) * (1 - targets)
        )

        alpha_t = (
            self.alpha * targets
            + (1 - self.alpha) * (1 - targets)
        )

        loss = (
            alpha_t
            * (1 - pt).pow(self.gamma)
            * bce
        )

        return loss.mean()

# ============================================================
# ASYMMETRIC LOSS
# ============================================================

class AsymmetricLoss(nn.Module):

    def __init__(
        self,
        gamma_pos=1,
        gamma_neg=4,
        clip=0.05,
        eps=1e-8
    ):

        super().__init__()

        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):

        positive = torch.sigmoid(logits)
        negative = 1 - positive

        negative = (
            negative + self.clip
        ).clamp(max=1)

        loss = (
            targets * torch.log(
                positive.clamp(min=self.eps)
            )
            +
            (1 - targets) * torch.log(
                negative.clamp(min=self.eps)
            )
        )

        pt = (
            positive * targets
            + negative * (1 - targets)
        )

        gamma = (
            self.gamma_pos * targets
            + self.gamma_neg * (1 - targets)
        )

        weight = (1 - pt).pow(gamma)

        return -(loss * weight).mean()

# ============================================================
# MODEL CONSTRUCTION
# ============================================================

def build_model():

    if args.backbone == "densenet121":

        model = models.densenet121(
            weights=models.DenseNet121_Weights.DEFAULT
        )

        model.classifier = nn.Linear(
            model.classifier.in_features,
            len(CLASSES)
        )

        feature_blocks = [
            model.features.denseblock4,
            model.features.norm5
        ]

        head = model.classifier

    elif args.backbone == "resnet50":

        model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            len(CLASSES)
        )

        feature_blocks = [model.layer4]
        head = model.fc

    else:

        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            len(CLASSES)
        )

        feature_blocks = [
            model.features[-2],
            model.features[-1]
        ]

        head = model.classifier

    for parameter in model.parameters():
        parameter.requires_grad = False

    for block in feature_blocks:

        for parameter in block.parameters():
            parameter.requires_grad = True

    for parameter in head.parameters():
        parameter.requires_grad = True

    feature_parameters = [
        parameter
        for block in feature_blocks
        for parameter in block.parameters()
    ]

    return model, feature_parameters, head

# ============================================================
# EVALUATION
# ============================================================

def validation_metrics(labels, probabilities):

    aucs = []
    aps = []

    for i in range(len(CLASSES)):

        actual = labels[:, i]
        scores = probabilities[:, i]

        if len(np.unique(actual)) == 2:

            aucs.append(
                roc_auc_score(actual, scores)
            )

            aps.append(
                average_precision_score(actual, scores)
            )

    if not aucs:
        raise ValueError(
            "No evaluable validation classes."
        )

    return {
        "macro_auroc": float(np.mean(aucs)),
        "macro_average_precision": float(np.mean(aps)),
        "evaluated_classes": len(aucs)
    }

# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    if MODEL_PATH.exists() or HISTORY_PATH.exists():
        raise FileExistsError(
            "This experiment already exists. "
            "Use another seed or archive the previous run."
        )

    train_dataset = XRayDataset(
        TRAIN_CSV,
        train_transform
    )

    val_dataset = XRayDataset(
        VAL_CSV,
        val_transform
    )

    # Check the aligned train/validation/test split files.

    test_df = pd.read_csv(
        ROOT / "research_v4/caption/aligned_classifier/aligned_classifier_test.csv"
    )

    datasets = {
        "train": train_dataset.df,
        "val": val_dataset.df,
        "test": test_df
    }

    for name, df in datasets.items():

        for column in ["report_file", "image_id"]:

            if df[column].isna().any():
                raise ValueError(
                    f"Missing {column} in {name}"
                )

    for a, b in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]:

        for column in ["report_file", "image_id"]:

            overlap = (
                set(datasets[a][column])
                & set(datasets[b][column])
            )

            if overlap:
                raise ValueError(
                    f"Leakage: {a}/{b}, {column}"
                )

    positives = train_dataset.labels.sum(axis=0)
    negatives = len(train_dataset) - positives

    if (positives == 0).any():
        raise ValueError(
            "A training class has no positive examples."
        )

    weights = np.clip(
        negatives / np.maximum(positives, 1),
        1,
        30
    )

    pos_weight = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    sampler = None

    if args.sampling == "balanced":

        # Experimental multi-label sampling.
        # Increase sampling of rare positive examples.

        rarity = np.sqrt(weights)

        sample_weights = np.maximum(
            1.0,
            (
                train_dataset.labels
                * rarity
            ).max(axis=1)
        )

        sampler = WeightedRandomSampler(
            weights=torch.tensor(
                sample_weights,
                dtype=torch.double
            ),
            num_samples=len(train_dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(
                args.seed
            )
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
        generator=torch.Generator().manual_seed(
            args.seed
        )
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    model, feature_parameters, head = build_model()
    model = model.to(device)

    if args.loss == "weighted_bce":

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )

    elif args.loss == "focal":

        criterion = FocalLoss(
            gamma=2,
            alpha=0.75
        )

    elif args.loss == "asymmetric":

        criterion = AsymmetricLoss()

    else:

        criterion = nn.BCEWithLogitsLoss()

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

    print("=" * 70)
    print("RESEARCH CLASSIFIER EXPERIMENT")
    print("=" * 70)

    print("Experiment:", RUN_NAME)
    print("Device:", device)
    print("CPU threads:", torch.get_num_threads())
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Training batches:", len(train_loader))
    print("Epochs:", args.epochs)
    print("Loss:", args.loss)
    print("Sampling:", args.sampling)

    print("\nClass counts:")

    for name, count in zip(CLASSES, positives):
        print(f"{name:20s}: {int(count)}")

    print("\nTrainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    history = []
    best_ap = -1.0

    for epoch in range(1, args.epochs + 1):

        start = time.time()

        model.train()

        # Keep frozen batch-normalization layers fixed.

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

        train_loss = 0.0

        print(
            f"\nEPOCH {epoch}/{args.epochs}",
            flush=True
        )

        for batch, (images, labels) in enumerate(
            train_loader,
            start=1
        ):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            loss = criterion(logits, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5
            )

            optimizer.step()

            train_loss += loss.item() * len(images)

            if batch % 25 == 0:

                elapsed = (time.time() - start) / 60

                print(
                    f"Batch {batch}/{len(train_loader)}"
                    f" | Loss: {loss.item():.4f}"
                    f" | Time: {elapsed:.1f} min",
                    flush=True
                )

        train_loss /= len(train_dataset)

        model.eval()

        val_loss = 0.0
        all_labels = []
        all_probs = []

        with torch.inference_mode():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                logits = model(images)

                loss = criterion(logits, labels)

                val_loss += loss.item() * len(images)

                all_labels.append(
                    labels.cpu().numpy()
                )

                all_probs.append(
                    torch.sigmoid(logits).cpu().numpy()
                )

        val_loss /= len(val_dataset)

        labels = np.concatenate(all_labels)
        probabilities = np.concatenate(all_probs)

        metrics = validation_metrics(
            labels,
            probabilities
        )

        elapsed = (time.time() - start) / 60

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "epoch_minutes": elapsed,
            **metrics
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        print(json.dumps(record, indent=2))

        # Select checkpoint using validation macro AP.
        # Never use test metrics for checkpoint selection.

        if metrics["macro_average_precision"] > best_ap:

            best_ap = metrics[
                "macro_average_precision"
            ]

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "architecture": args.backbone,
                "loss": args.loss,
                "sampling": args.sampling,
                "configuration": vars(args),
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "validation_metrics": metrics,
                "training_csv": str(TRAIN_CSV),
                "validation_csv": str(VAL_CSV),
                "selection_metric": "macro_average_precision"
            }, MODEL_PATH)

            np.save(
                RESULT_DIR /
                f"{RUN_NAME}_val_probabilities.npy",
                probabilities
            )

            np.save(
                RESULT_DIR /
                f"{RUN_NAME}_val_labels.npy",
                labels
            )

            val_dataset.df[
                ["image_id", "report_file"]
            ].to_csv(
                RESULT_DIR /
                f"{RUN_NAME}_val_image_ids.csv",
                index=False
            )

            print(
                "BEST MODEL SAVED:",
                MODEL_PATH,
                flush=True
            )

    print("\nTRAINING COMPLETE")
    print("Best validation macro AP:", best_ap)
    print("Checkpoint:", MODEL_PATH)
    print("Training history:", HISTORY_PATH)

if __name__ == "__main__":
    main()



