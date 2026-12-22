from pathlib import Path

import numpy as np
import torch
from PIL import Image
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

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


def get_samples():

    samples = []

    for true_id, class_name in enumerate(CLASSES):

        folder = CACHE_ROOT / class_name

        for path in sorted(folder.glob("*.png")):

            samples.append(
                (path, true_id)
            )

    return samples


def main():

    samples = get_samples()

    print("=" * 72)
    print("V3 CLASS-SPECIFIC THRESHOLD SEARCH")
    print("=" * 72)

    print("Images:", len(samples))

    model, _ = get_disease_model_v3()

    device = next(
        model.parameters()
    ).device

    y_true = []
    y_pred = []
    confidence = []
    margin = []

    with torch.inference_mode():

        for index, (
            image_path,
            true_id
        ) in enumerate(
            samples,
            start=1
        ):

            with Image.open(image_path) as image:

                image = image.convert("RGB")

                x = (
                    transform(image)
                    .unsqueeze(0)
                    .to(device)
                )

            probabilities = torch.softmax(
                model(x),
                dim=1
            )[0]

            sorted_probs, sorted_ids = torch.sort(
                probabilities,
                descending=True
            )

            pred = int(
                sorted_ids[0].item()
            )

            conf = float(
                sorted_probs[0].item()
            )

            second = float(
                sorted_probs[1].item()
            )

            y_true.append(true_id)
            y_pred.append(pred)
            confidence.append(conf)
            margin.append(conf - second)

            if index % 200 == 0:

                print(
                    f"Processed "
                    f"{index}/{len(samples)}",
                    flush=True
                )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidence = np.asarray(confidence)
    margin = np.asarray(margin)

    confidence_grid = np.arange(
        0.50,
        1.00,
        0.025
    )

    margin_grid = np.arange(
        0.00,
        0.51,
        0.05
    )

    print()
    print("=" * 72)
    print(
        "BEST RULE PER PREDICTED CLASS"
    )
    print("=" * 72)

    for class_id, class_name in enumerate(CLASSES):

        predicted_class = (
            y_pred == class_id
        )

        total_predictions = int(
            predicted_class.sum()
        )

        print()
        print("-" * 72)
        print(class_name)
        print(
            "Raw predictions:",
            total_predictions
        )

        candidates = []

        for conf_threshold in confidence_grid:

            for margin_threshold in margin_grid:

                accepted = (
                    predicted_class
                    &
                    (
                        confidence
                        >= conf_threshold
                    )
                    &
                    (
                        margin
                        >= margin_threshold
                    )
                )

                count = int(
                    accepted.sum()
                )

                if count < 20:
                    continue

                correct = int(
                    (
                        accepted
                        &
                        (y_true == class_id)
                    ).sum()
                )

                precision = (
                    correct / count
                )

                true_class_total = int(
                    (y_true == class_id).sum()
                )

                recall = (
                    correct
                    / true_class_total
                )

                candidates.append(
                    {
                        "confidence":
                            conf_threshold,
                        "margin":
                            margin_threshold,
                        "accepted":
                            count,
                        "correct":
                            correct,
                        "precision":
                            precision,
                        "recall":
                            recall,
                    }
                )

        # Prefer >=90% precision.
        high_precision = [
            item
            for item in candidates
            if item["precision"] >= 0.90
        ]

        if high_precision:

            best = max(
                high_precision,
                key=lambda item: (
                    item["recall"],
                    item["accepted"]
                )
            )

            print(
                "Found >=90% precision rule."
            )

        else:

            best = max(
                candidates,
                key=lambda item: (
                    item["precision"],
                    item["accepted"]
                )
            )

            print(
                "No >=90% precision rule found."
            )

        print(
            f"Confidence >= "
            f"{best['confidence'] * 100:.1f}%"
        )

        print(
            f"Margin >= "
            f"{best['margin'] * 100:.1f}%"
        )

        print(
            "Accepted:",
            best["accepted"]
        )

        print(
            "Correct:",
            best["correct"]
        )

        print(
            f"Precision: "
            f"{best['precision'] * 100:.2f}%"
        )

        print(
            f"Recall: "
            f"{best['recall'] * 100:.2f}%"
        )

    print()
    print("=" * 72)
    print("SEARCH COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()