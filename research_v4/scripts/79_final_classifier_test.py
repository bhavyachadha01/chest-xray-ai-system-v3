import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "research_v4/results/evaluation"
OUTPUT.mkdir(parents=True, exist_ok=True)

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

parser.add_argument(
    "--checkpoint",
    required=True
)

parser.add_argument(
    "--threads",
    type=int,
    default=8
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=8
)

args = parser.parse_args()

torch.set_num_threads(args.threads)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = Path(args.checkpoint)

if not CHECKPOINT.is_absolute():
    CHECKPOINT = ROOT / CHECKPOINT

CSV_PATH = ROOT / "research_v4/caption/aligned_classifier/aligned_classifier_test.csv"

RUN_NAME = CHECKPOINT.stem + "_FINAL_TEST"

transform = transforms.Compose([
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

    def __init__(self, csv_path):

        self.df = pd.read_csv(csv_path)

        self.labels = self.df[CLASSES].to_numpy(
            dtype=np.float32
        )

        assert np.isin(self.labels, [0, 1]).all()
        assert not self.df["image_id"].duplicated().any()
        assert not self.df["image_id"].isna().any()
        assert not self.df["report_file"].isna().any()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = Path(row["image_path"])

        if not path.is_absolute():
            path = ROOT / path

        with Image.open(path) as image:

            image = transform(
                image.convert("RGB")
            )

        labels = torch.tensor(
            self.labels[index],
            dtype=torch.float32
        )

        return image, labels

# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["classes"] == CLASSES

    architecture = checkpoint[
        "architecture"
    ].lower()

    if architecture == "densenet121":

        model = models.densenet121(
            weights=None
        )

        model.classifier = nn.Linear(
            model.classifier.in_features,
            len(CLASSES)
        )

    elif architecture == "resnet50":

        model = models.resnet50(
            weights=None
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            len(CLASSES)
        )

    elif architecture == "efficientnet_b0":

        model = models.efficientnet_b0(
            weights=None
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            len(CLASSES)
        )

    else:

        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint

# ============================================================
# EVALUATION
# ============================================================

def safe_div(a, b):
    return float(a / b) if b else np.nan


def main():

    model, checkpoint = load_model()

    dataset = XRayDataset(CSV_PATH)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    print("=" * 70)
    print("FROZEN FINAL CLASSIFIER TEST EVALUATION")
    print("=" * 70)

    print("Model:", RUN_NAME)
    print("Device:", device)
    print("Architecture:", checkpoint["architecture"])
    print("Best epoch:", checkpoint.get("epoch"))
    print("Test images:", len(dataset))

    all_labels = []
    all_scores = []
    all_logits = []

    with torch.inference_mode():

        for batch, (images, labels) in enumerate(
            loader,
            start=1
        ):

            images = images.to(device)

            logits = model(images)

            probabilities = torch.sigmoid(logits)

            all_labels.append(labels.numpy())

            all_logits.append(
                logits.cpu().numpy()
            )

            all_scores.append(
                probabilities.cpu().numpy()
            )

            if batch % 10 == 0:

                print(
                    f"Batch {batch}/{len(loader)}",
                    flush=True
                )

    y = np.concatenate(all_labels).astype(int)
    p = np.concatenate(all_scores)
    z = np.concatenate(all_logits)

    assert np.array_equal(
        y,
        dataset.labels
    )

    assert np.isfinite(p).all()

    # Fixed threshold for preliminary comparison.
    # Final thresholds will be fitted separately.
    pred = (p >= 0.50).astype(int)

    rows = []

    for i, disease in enumerate(CLASSES):

        actual = y[:, i]
        scores = p[:, i]
        predicted = pred[:, i]

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ).ravel()

        valid = len(np.unique(actual)) == 2

        rows.append({
            "finding": disease,
            "positive_samples": int(actual.sum()),
            "negative_samples": int((actual == 0).sum()),
            "precision": precision_score(
                actual,
                predicted,
                zero_division=0
            ),
            "recall": recall_score(
                actual,
                predicted,
                zero_division=0
            ),
            "specificity": safe_div(tn, tn+fp),
            "F1": f1_score(
                actual,
                predicted,
                zero_division=0
            ),
            "AUROC": (
                roc_auc_score(actual, scores)
                if valid else np.nan
            ),
            "average_precision": (
                average_precision_score(actual, scores)
                if valid else np.nan
            ),
            "brier_score": brier_score_loss(
                actual,
                scores
            ),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn
        })

    metrics = pd.DataFrame(rows)

    summary = {
        "model": RUN_NAME,
        "architecture": checkpoint["architecture"],
        "loss": checkpoint.get("loss"),
        "sampling": checkpoint.get("sampling"),
        "evaluation_split": "validation",
        "images": len(y),
        "threshold": 0.50,
        "micro_F1": f1_score(
            y, pred,
            average="micro",
            zero_division=0
        ),
        "macro_F1": f1_score(
            y, pred,
            average="macro",
            zero_division=0
        ),
        "macro_AUROC": metrics["AUROC"].mean(),
        "macro_average_precision": (
            metrics["average_precision"].mean()
        ),
        "macro_brier": metrics["brier_score"].mean()
    }

    metrics.to_csv(
        OUTPUT / f"{RUN_NAME}_val_metrics.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        OUTPUT / f"{RUN_NAME}_val_summary.csv",
        index=False
    )

    np.save(
        OUTPUT / f"{RUN_NAME}_val_labels.npy",
        y
    )

    np.save(
        OUTPUT / f"{RUN_NAME}_val_probabilities.npy",
        p
    )

    np.save(
        OUTPUT / f"{RUN_NAME}_val_logits.npy",
        z
    )

    np.save(
        OUTPUT / f"{RUN_NAME}_val_predictions.npy",
        pred
    )

    dataset.df[
        ["image_id", "report_file"]
    ].to_csv(
        OUTPUT / f"{RUN_NAME}_val_image_ids.csv",
        index=False
    )

    print("\nPER-CLASS RESULTS")
    print(metrics.round(4).to_string(index=False))

    print("\nOVERALL RESULTS")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nEVALUATION COMPLETE")
    print("Saved:", OUTPUT)
    print("Test set was not accessed.")
    print("Fixed 0.50 threshold is preliminary.")
    print("Incomplete annotations remain a limitation.")

if __name__ == "__main__":
    main()

