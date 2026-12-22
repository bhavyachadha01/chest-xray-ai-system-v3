from pathlib import Path

from src.predict_disease_v3 import predict_disease_v3


ROOT = Path(__file__).resolve().parent

CACHE = (
    ROOT
    / "research_v4"
    / "cache"
    / "disease_v3"
    / "validation"
)

CLASSES = [
    "NORMAL",
    "PNEUMONIA",
    "TUBERCULOSIS",
]


print("=" * 65)
print("V3 LOCAL KNOWN-SAMPLE SANITY TEST")
print("=" * 65)


correct = 0

for true_class in CLASSES:

    class_dir = CACHE / true_class

    images = sorted(
        class_dir.glob("*.png")
    )

    if not images:
        raise RuntimeError(
            f"No cached images found for {true_class}: {class_dir}"
        )

    image_path = images[0]

    result = predict_disease_v3(
        image_path
    )

    predicted = result["disease"]
    confidence = result["confidence"]

    if predicted == true_class:
        correct += 1

    print()
    print("-" * 65)

    print(
        "TRUE:",
        true_class
    )

    print(
        "PREDICTED:",
        predicted
    )

    print(
        "CONFIDENCE:",
        f"{confidence * 100:.2f}%"
    )

    print(
        "IMAGE:",
        image_path.name
    )

    print("PROBABILITIES:")

    for disease, probability in (
        result["probabilities"].items()
    ):

        print(
            f"  {disease:12s}: "
            f"{probability * 100:.2f}%"
        )


print()
print("=" * 65)

print(
    f"CORRECT: {correct}/3"
)

print(
    "SANITY TEST:",
    "PASS" if correct == 3 else "CHECK REQUIRED"
)

print("=" * 65)