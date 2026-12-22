import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "research_v4" / "disease_classifier"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "realsudarshan/chest-xray-tb-pneumonia"

CLASSES = [
    "NORMAL",
    "PNEUMONIA",
    "TUBERCULOSIS",
]

NUM_CLASSES = 3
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


def collect_balanced_samples(
    split,
    per_class,
):

    print()
    print(
        f"Collecting balanced {split} samples..."
    )

    ds = load_dataset(
        DATASET_NAME,
        split=split,
        streaming=True
    )

    collected = {
        0: [],
        1: [],
        2: [],
    }

    for sample in ds:

        label = int(
            sample["label"]
        )

        if len(collected[label]) >= per_class:
            continue

        image = sample["image"]

        if not isinstance(image, Image.Image):
            continue

        collected[label].append(
            image.convert("RGB").copy()
        )

        if all(
            len(collected[i]) >= per_class
            for i in range(NUM_CLASSES)
        ):
            break

    for i, name in enumerate(CLASSES):

        print(
            f"{name}: "
            f"{len(collected[i])}"
        )

        if len(collected[i]) < per_class:

            raise RuntimeError(
                f"Could not collect {per_class} "
                f"samples for {name} "
                f"from split={split}."
            )

    samples = []

    for label in range(NUM_CLASSES):

        for image in collected[label]:

            samples.append(
                (image, label)
            )

    random.Random(SEED).shuffle(
        samples
    )

    return samples


class MemoryChestDataset(Dataset):

    def __init__(
        self,
        samples,
        transform
    ):

        self.samples = samples
        self.transform = transform

    def __len__(self):

        return len(
            self.samples
        )

    def __getitem__(
        self,
        index
    ):

        image, label = (
            self.samples[index]
        )

        image = (
            self.transform(image)
        )

        return image, label


def make_model():

    model = models.densenet121(
        weights=models.DenseNet121_Weights.DEFAULT
    )

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    model.classifier = nn.Linear(
        model.classifier.in_features,
        NUM_CLASSES
    )

    return model


def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    loss_sum = 0.0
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

            batch_size = (
                labels.size(0)
            )

            loss_sum += (
                loss.item()
                * batch_size
            )

            predictions = (
                logits.argmax(dim=1)
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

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
            loss_sum / max(total, 1),

        "accuracy":
            correct / max(total, 1),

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

    parser.add_argument(
        "--train-per-class",
        type=int,
        default=500
    )

    parser.add_argument(
        "--val-per-class",
        type=int,
        default=200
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
    print("BALANCED DISEASE CLASSIFIER V2")
    print("=" * 70)

    print("Device:", device)
    print("Classes:", CLASSES)

    train_samples = (
        collect_balanced_samples(
            "train",
            args.train_per_class
        )
    )

    val_samples = (
        collect_balanced_samples(
            "validation",
            args.val_per_class
        )
    )

    print()
    print(
        "Total training samples:",
        len(train_samples)
    )

    print(
        "Total validation samples:",
        len(val_samples)
    )

    train_dataset = MemoryChestDataset(
        train_samples,
        train_transform
    )

    val_dataset = MemoryChestDataset(
        val_samples,
        val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    model = make_model().to(
        device
    )

    criterion = (
        nn.CrossEntropyLoss()
    )

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    best_val_loss = float(
        "inf"
    )

    checkpoint_path = (
        MODEL_DIR
        / "densenet121_disease_v2_seed42.pth"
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
        correct = 0
        total = 0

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

            logits = model(
                images
            )

            loss = criterion(
                logits,
                labels
            )

            loss.backward()
            optimizer.step()

            batch_size = (
                labels.size(0)
            )

            running_loss += (
                loss.item()
                * batch_size
            )

            total += batch_size

            correct += (
                logits.argmax(dim=1)
                == labels
            ).sum().item()

            if batch_index % 25 == 0:

                print(
                    f"batch {batch_index}/"
                    f"{len(train_loader)} "
                    f"loss={loss.item():.4f} "
                    f"accuracy="
                    f"{correct/max(total,1):.4f}",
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
            f"train_loss="
            f"{train_loss:.6f}"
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

        print(
            "Validation confusion:"
        )

        print(
            validation["confusion"]
        )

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

                    "balanced_training":
                        True,

                    "train_per_class":
                        args.train_per_class,

                    "val_per_class":
                        args.val_per_class,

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