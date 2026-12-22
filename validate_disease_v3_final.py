from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torchvision import transforms

from src.predict_disease_v3 import get_disease_model_v3


ROOT = Path(__file__).resolve().parent

CACHE_ROOT = (
    ROOT
    / "research_v4"
    / "cache"
    / "disease_v3"
    / "test"
)

CLASSES = [
    "NORMAL",
    "PNEUMONIA",
    "TUBERCULOSIS",
]

DATASET_NAME = (
    "realsudarshan/chest-xray-tb-pneumonia"
)

EXPECTED_TEST_SIZE = 1951


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


def count_cached():

    counts = {}

    for class_name in CLASSES:

        class_dir = (
            CACHE_ROOT
            / class_name
        )

        if not class_dir.exists():

            counts[class_name] = 0

        else:

            counts[class_name] = len(
                list(
                    class_dir.glob(
                        "*.png"
                    )
                )
            )

    return counts


def build_test_cache():

    CACHE_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    for class_name in CLASSES:

        (
            CACHE_ROOT
            / class_name
        ).mkdir(
            parents=True,
            exist_ok=True
        )

    existing = count_cached()

    existing_total = sum(
        existing.values()
    )

    if existing_total == EXPECTED_TEST_SIZE:

        print(
            "Complete local test cache found."
        )

        print(
            "Cached counts:",
            existing
        )

        return

    print("=" * 65)
    print("BUILDING LOCAL TEST CACHE")
    print("=" * 65)

    print(
        "Existing cached images:",
        existing
    )

    dataset = load_dataset(
        DATASET_NAME,
        split="test",
        streaming=True
    )

    counters = {
        0: 0,
        1: 0,
        2: 0,
    }

    processed = 0

    for sample in dataset:

        label = int(
            sample["label"]
        )

        image = sample["image"]

        if not isinstance(
            image,
            Image.Image
        ):
            continue

        output_path = (
            CACHE_ROOT
            / CLASSES[label]
            / f"{counters[label]:05d}.png"
        )

        # Allows safe restart if some files
        # were already cached.
        if not output_path.exists():

            image.convert(
                "RGB"
            ).save(
                output_path
            )

        counters[label] += 1
        processed += 1

        if processed % 100 == 0:

            print(
                f"Cached/checked: "
                f"{processed}/"
                f"{EXPECTED_TEST_SIZE}",
                flush=True
            )

    print()
    print(
        "Final cached counts:",
        count_cached()
    )


def collect_local_samples():

    samples = []

    for label, class_name in enumerate(
        CLASSES
    ):

        class_dir = (
            CACHE_ROOT
            / class_name
        )

        for path in sorted(
            class_dir.glob("*.png")
        ):

            samples.append(
                (
                    path,
                    label
                )
            )

    return samples


def main():

    build_test_cache()

    samples = collect_local_samples()

    print()
    print("=" * 65)
    print("FINAL V3 TEST VALIDATION")
    print("=" * 65)

    print(
        "Images available:",
        len(samples)
    )

    if len(samples) != EXPECTED_TEST_SIZE:

        print(
            "WARNING: Expected",
            EXPECTED_TEST_SIZE,
            "test images but found",
            len(samples)
        )

    model, checkpoint = (
        get_disease_model_v3()
    )

    device = next(
        model.parameters()
    ).device

    y_true = []
    y_pred = []

    with torch.inference_mode():

        for index, (
            image_path,
            true_label
        ) in enumerate(
            samples,
            start=1
        ):

            with Image.open(
                image_path
            ) as image:

                image = (
                    image
                    .convert("RGB")
                )

                x = (
                    transform(image)
                    .unsqueeze(0)
                    .to(device)
                )

            logits = model(x)

            prediction = int(
                logits.argmax(
                    dim=1
                ).item()
            )

            y_true.append(
                true_label
            )

            y_pred.append(
                prediction
            )

            if index % 100 == 0:

                print(
                    f"Evaluated: "
                    f"{index}/"
                    f"{len(samples)}",
                    flush=True
                )

    y_true = np.asarray(
        y_true
    )

    y_pred = np.asarray(
        y_pred
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted"
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    print()
    print("=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    print(
        "Images:",
        len(y_true)
    )

    print(
        f"Accuracy: "
        f"{accuracy:.4f}"
    )

    print(
        f"Macro F1: "
        f"{macro_f1:.4f}"
    )

    print(
        f"Weighted F1: "
        f"{weighted_f1:.4f}"
    )

    print()
    print("Confusion Matrix")
    print(
        "Rows = true, "
        "columns = predicted"
    )

    print(
        "Order:",
        CLASSES
    )

    print(
        matrix
    )

    print()
    print(
        "Classification Report"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            digits=4,
            zero_division=0
        )
    )

    print(
        "Checkpoint validation accuracy:",
        checkpoint.get(
            "validation_accuracy"
        )
    )

    print(
        "Checkpoint validation loss:",
        checkpoint.get(
            "validation_loss"
        )
    )


if __name__ == "__main__":
    main()