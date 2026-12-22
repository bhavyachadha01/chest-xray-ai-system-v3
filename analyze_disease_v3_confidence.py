from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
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
                (
                    path,
                    true_id
                )
            )

    return samples


def evaluate_rule(
    true_labels,
    predicted_labels,
    confidences,
    margins,
    confidence_threshold,
    margin_threshold
):

    accepted = (
        (confidences >= confidence_threshold)
        &
        (margins >= margin_threshold)
    )

    accepted_count = int(
        accepted.sum()
    )

    total = len(
        true_labels
    )

    coverage = (
        accepted_count / total
        if total
        else 0
    )

    if accepted_count:

        accepted_accuracy = float(
            (
                predicted_labels[accepted]
                ==
                true_labels[accepted]
            ).mean()
        )

    else:

        accepted_accuracy = 0.0

    # --------------------------------------------------------
    # Accepted confusion matrix
    # --------------------------------------------------------

    if accepted_count:

        matrix = confusion_matrix(
            true_labels[accepted],
            predicted_labels[accepted],
            labels=[0, 1, 2]
        )

    else:

        matrix = np.zeros(
            (3, 3),
            dtype=int
        )

    # --------------------------------------------------------
    # TB-specific accepted precision
    # --------------------------------------------------------

    accepted_tb = (
        accepted
        &
        (predicted_labels == 2)
    )

    accepted_tb_count = int(
        accepted_tb.sum()
    )

    if accepted_tb_count:

        tb_precision = float(
            (
                true_labels[accepted_tb]
                == 2
            ).mean()
        )

    else:

        tb_precision = 0.0

    # --------------------------------------------------------
    # How many true samples remain accepted
    # --------------------------------------------------------

    accepted_by_true_class = {}

    for class_id, class_name in enumerate(CLASSES):

        class_mask = (
            true_labels == class_id
        )

        accepted_class = int(
            (
                accepted
                &
                class_mask
            ).sum()
        )

        total_class = int(
            class_mask.sum()
        )

        accepted_by_true_class[
            class_name
        ] = (
            accepted_class,
            total_class
        )

    return {
        "confidence_threshold":
            confidence_threshold,

        "margin_threshold":
            margin_threshold,

        "accepted":
            accepted_count,

        "total":
            total,

        "coverage":
            coverage,

        "accepted_accuracy":
            accepted_accuracy,

        "tb_predictions":
            accepted_tb_count,

        "tb_precision":
            tb_precision,

        "matrix":
            matrix,

        "accepted_by_true_class":
            accepted_by_true_class,
    }


def main():

    samples = get_samples()

    print("=" * 72)
    print("V3 CONFIDENCE / ABSTENTION ANALYSIS")
    print("=" * 72)

    print(
        "Images:",
        len(samples)
    )

    if not samples:
        raise RuntimeError(
            "No cached V3 test images found."
        )

    model, checkpoint = (
        get_disease_model_v3()
    )

    device = next(
        model.parameters()
    ).device

    true_labels = []
    predicted_labels = []
    confidences = []
    margins = []

    with torch.inference_mode():

        for index, (
            image_path,
            true_id
        ) in enumerate(
            samples,
            start=1
        ):

            with Image.open(
                image_path
            ) as image:

                image = image.convert(
                    "RGB"
                )

                x = (
                    transform(image)
                    .unsqueeze(0)
                    .to(device)
                )

            logits = model(x)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

            sorted_probs, sorted_ids = (
                torch.sort(
                    probabilities,
                    descending=True
                )
            )

            pred_id = int(
                sorted_ids[0].item()
            )

            confidence = float(
                sorted_probs[0].item()
            )

            second = float(
                sorted_probs[1].item()
            )

            margin = (
                confidence
                - second
            )

            true_labels.append(
                true_id
            )

            predicted_labels.append(
                pred_id
            )

            confidences.append(
                confidence
            )

            margins.append(
                margin
            )

            if index % 100 == 0:

                print(
                    f"Evaluated: "
                    f"{index}/{len(samples)}",
                    flush=True
                )

    true_labels = np.asarray(
        true_labels
    )

    predicted_labels = np.asarray(
        predicted_labels
    )

    confidences = np.asarray(
        confidences
    )

    margins = np.asarray(
        margins
    )

    print()
    print("=" * 72)
    print("RAW MODEL")
    print("=" * 72)

    raw_accuracy = float(
        (
            predicted_labels
            ==
            true_labels
        ).mean()
    )

    print(
        f"Raw accuracy: "
        f"{raw_accuracy * 100:.2f}%"
    )

    print()
    print(
        confusion_matrix(
            true_labels,
            predicted_labels,
            labels=[0, 1, 2]
        )
    )

    # --------------------------------------------------------
    # Candidate application rules
    # --------------------------------------------------------

    rules = [
        (0.60, 0.05),
        (0.65, 0.05),
        (0.70, 0.10),
        (0.75, 0.10),
        (0.80, 0.10),
        (0.80, 0.15),
        (0.85, 0.15),
        (0.90, 0.20),
    ]

    print()
    print("=" * 72)
    print("ABSTENTION RULE COMPARISON")
    print("=" * 72)

    for confidence_threshold, margin_threshold in rules:

        result = evaluate_rule(
            true_labels,
            predicted_labels,
            confidences,
            margins,
            confidence_threshold,
            margin_threshold
        )

        print()
        print("-" * 72)

        print(
            f"CONFIDENCE >= "
            f"{confidence_threshold * 100:.0f}%"
            f" | MARGIN >= "
            f"{margin_threshold * 100:.0f}%"
        )

        print(
            f"Accepted: "
            f"{result['accepted']}/"
            f"{result['total']}"
        )

        print(
            f"Coverage: "
            f"{result['coverage'] * 100:.2f}%"
        )

        print(
            f"Accuracy among accepted: "
            f"{result['accepted_accuracy'] * 100:.2f}%"
        )

        print(
            f"Accepted TB predictions: "
            f"{result['tb_predictions']}"
        )

        print(
            f"TB precision among accepted: "
            f"{result['tb_precision'] * 100:.2f}%"
        )

        print(
            "Accepted by true class:"
        )

        for class_name in CLASSES:

            accepted_class, total_class = (
                result[
                    "accepted_by_true_class"
                ][class_name]
            )

            print(
                f"  {class_name:12s}: "
                f"{accepted_class}/"
                f"{total_class}"
            )

        print(
            "Accepted confusion matrix:"
        )

        print(
            result["matrix"]
        )

    print()
    print("=" * 72)
    print("ANALYSIS COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()