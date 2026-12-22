import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from PIL import Image
from torch.utils.data import IterableDataset, DataLoader
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "research_v4" / "disease_classifier"
RESULT_DIR = ROOT / "research_v4" / "results" / "disease_classifier"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["NORMAL", "PNEUMONIA", "TUBERCULOSIS"]
NUM_CLASSES = 3

DATASET_NAME = "realsudarshan/chest-xray-tb-pneumonia"

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(7),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


class StreamingChestDataset(IterableDataset):

    def __init__(self, split, transform, max_samples=None):
        self.split = split
        self.transform = transform
        self.max_samples = max_samples

    def __iter__(self):

        ds = load_dataset(
            DATASET_NAME,
            split=self.split,
            streaming=True
        )

        # Deterministic streamed shuffle for training.
        if self.split == "train":
            ds = ds.shuffle(
                seed=SEED,
                buffer_size=2000
            )

        count = 0

        for sample in ds:

            image = sample["image"]

            if not isinstance(image, Image.Image):
                continue

            image = image.convert("RGB")

            x = self.transform(image)
            y = int(sample["label"])

            yield x, y

            count += 1

            if (
                self.max_samples is not None
                and count >= self.max_samples
            ):
                break


def make_model():

    weights = models.DenseNet121_Weights.DEFAULT

    model = models.densenet121(
        weights=weights
    )

    # Freeze feature extractor initially.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    in_features = model.classifier.in_features

    model.classifier = nn.Linear(
        in_features,
        NUM_CLASSES
    )

    return model


def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.long
    )

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

            total_loss += (
                loss.item()
                * labels.size(0)
            )

            predictions = logits.argmax(
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            for true, pred in zip(
                labels.cpu(),
                predictions.cpu()
            ):
                confusion[
                    int(true),
                    int(pred)
                ] += 1

    return {
        "loss":
            total_loss / max(total, 1),

        "accuracy":
            correct / max(total, 1),

        "count":
            total,

        "confusion":
            confusion,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=3
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    # Start with a useful but CPU-manageable subset.
    parser.add_argument(
        "--train-samples",
        type=int,
        default=3000
    )

    parser.add_argument(
        "--val-samples",
        type=int,
        default=900
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3
    )

    args = parser.parse_args()

    torch.set_num_threads(
        args.threads
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("DISEASE CLASSIFIER V1")
    print("=" * 70)

    print("Device:", device)
    print("Classes:", CLASSES)
    print(
        "Training streamed samples:",
        args.train_samples
    )
    print(
        "Validation streamed samples:",
        args.val_samples
    )

    train_dataset = StreamingChestDataset(
        "train",
        train_transform,
        args.train_samples
    )

    val_dataset = StreamingChestDataset(
        "validation",
        val_transform,
        args.val_samples
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=0
    )

    model = make_model().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    best_val_loss = float("inf")

    checkpoint_path = (
        MODEL_DIR
        / "densenet121_disease_v1_seed42.pth"
    )

    for epoch in range(
        1,
        args.epochs + 1
    ):

        print()
        print("=" * 70)
        print(
            f"EPOCH {epoch}/{args.epochs}"
        )
        print("=" * 70)

        model.train()

        running_loss = 0.0
        total = 0
        correct = 0

        for batch_index, (
            images,
            labels
        ) in enumerate(
            train_loader,
            start=1
        ):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            optimizer.step()

            batch_size = labels.size(0)

            running_loss += (
                loss.item()
                * batch_size
            )

            total += batch_size

            correct += (
                logits.argmax(dim=1)
                == labels
            ).sum().item()

            if batch_index % 50 == 0:

                print(
                    f"batch {batch_index} "
                    f"loss={loss.item():.4f} "
                    f"accuracy="
                    f"{correct / max(total,1):.4f}",
                    flush=True
                )

        train_loss = (
            running_loss
            / max(total, 1)
        )

        train_accuracy = (
            correct
            / max(total, 1)
        )

        validation = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        print()
        print(
            f"train_loss={train_loss:.6f}"
        )
        print(
            f"train_accuracy="
            f"{train_accuracy:.4f}"
        )
        print(
            f"val_loss="
            f"{validation['loss']:.6f}"
        )
        print(
            f"val_accuracy="
            f"{validation['accuracy']:.4f}"
        )

        print("Validation confusion:")
        print(validation["confusion"])

        if (
            validation["loss"]
            < best_val_loss
        ):

            best_val_loss = (
                validation["loss"]
            )

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "classes":
                        CLASSES,

                    "architecture":
                        "densenet121",

                    "image_size":
                        224,

                    "seed":
                        SEED,

                    "validation_loss":
                        validation["loss"],

                    "validation_accuracy":
                        validation["accuracy"],
                },
                checkpoint_path
            )

            print(
                "Saved best checkpoint:",
                checkpoint_path
            )

    print()
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        "Best validation loss:",
        best_val_loss
    )

    print(
        "Checkpoint:",
        checkpoint_path
    )


if __name__ == "__main__":
    main()