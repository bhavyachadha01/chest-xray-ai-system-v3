
import os
import time
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# ==========================================
# SETTINGS
# ==========================================

TRAIN_CSV = "processed/classifier_v2_train.csv"
VAL_CSV = "processed/classifier_v2_val.csv"

MODEL_PATH = "models/best_classifier_v2.pth"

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

BATCH_SIZE = 8
NUM_EPOCHS = 5
LEARNING_RATE = 0.0001
NUM_WORKERS = 0

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# DATASET
# ==========================================

class XRayDataset(Dataset):

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(
            row["image_path"]
        ).convert("RGB")

        image = transform(image)

        labels = torch.tensor(
            row[CLASSES].to_numpy(dtype="float32"),
            dtype=torch.float32
        )

        return image, labels


# ==========================================
# LOAD DATA
# ==========================================

train_dataset = XRayDataset(TRAIN_CSV)
val_dataset = XRayDataset(VAL_CSV)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

print("Device:", device)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ==========================================
# CLASS IMBALANCE HANDLING
# ==========================================

train_df = train_dataset.df

positive_counts = torch.tensor(
    train_df[CLASSES].sum().values,
    dtype=torch.float32
)

negative_counts = len(train_df) - positive_counts

pos_weight = (
    negative_counts /
    positive_counts.clamp(min=1)
)

# Limit extreme weights for rare classes.
pos_weight = pos_weight.clamp(max=30).to(device)

print("\nPositive class weights:")
for name, weight in zip(CLASSES, pos_weight.cpu().tolist()):
    print(f"{name:20s}: {weight:.2f}")


# ==========================================
# MODEL
# ==========================================

model = models.densenet121(
    weights=models.DenseNet121_Weights.DEFAULT
)

model.classifier = nn.Linear(
    model.classifier.in_features,
    len(CLASSES)
)

# Freeze feature extractor initially.
for parameter in model.features.parameters():
    parameter.requires_grad = False

model = model.to(device)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)


# ==========================================
# TRAINING
# ==========================================

def run_epoch(loader, training=True):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    for batch_number, (images, labels) in enumerate(
        loader, start=1
    ):

        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()

        if training and batch_number % 50 == 0:
            print(
                f"Batch {batch_number}/{len(loader)} "
                f"| Loss: {loss.item():.4f}",
                flush=True
            )

    return total_loss / len(loader)


# ==========================================
# MAIN
# ==========================================

def main():

    os.makedirs("models", exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):

        start = time.time()

        print(
            f"\nEPOCH {epoch}/{NUM_EPOCHS}",
            flush=True
        )

        train_loss = run_epoch(
            train_loader,
            training=True
        )

        val_loss = run_epoch(
            val_loader,
            training=False
        )

        print(
            f"Train Loss: {train_loss:.4f}\n"
            f"Validation Loss: {val_loss:.4f}\n"
            f"Time: {(time.time()-start)/60:.1f} minutes",
            flush=True
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "num_classes": len(CLASSES),
                "validation_loss": val_loss,
                "train_loss": train_loss,
                "pos_weight": pos_weight.cpu()
            }, MODEL_PATH)

            print(
                "Best V2 model saved:",
                MODEL_PATH,
                flush=True
            )

    print("\nTRAINING COMPLETE")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    main()
