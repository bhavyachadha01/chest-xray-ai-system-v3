import torch
from datasets import load_dataset
from torchvision import transforms

from src.predict_disease_v3 import get_disease_model_v3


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

dataset = load_dataset(
    "realsudarshan/chest-xray-tb-pneumonia",
    split="test",
    streaming=True
)

model, checkpoint = get_disease_model_v3()

device = next(
    model.parameters()
).device

found = set()

print("=" * 65)
print("DISEASE CLASSIFIER V3 - KNOWN SAMPLE CHECK")
print("=" * 65)

with torch.inference_mode():

    for sample in dataset:

        true_id = int(
            sample["label"]
        )

        true_name = CLASSES[
            true_id
        ]

        if true_name in found:
            continue

        image = sample[
            "image"
        ].convert("RGB")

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

        pred_id = int(
            probabilities.argmax().item()
        )

        pred_name = CLASSES[
            pred_id
        ]

        confidence = float(
            probabilities[pred_id].item()
        )

        print()
        print("-" * 65)

        print(
            "TRUE:",
            true_name
        )

        print(
            "PREDICTED:",
            pred_name
        )

        print(
            "CONFIDENCE:",
            f"{confidence * 100:.2f}%"
        )

        print("PROBABILITIES:")

        for i, name in enumerate(
            CLASSES
        ):

            print(
                f"  {name:12s}: "
                f"{float(probabilities[i]) * 100:.2f}%"
            )

        found.add(
            true_name
        )

        if len(found) == 3:
            break


print()
print("=" * 65)
print("TEST COMPLETE")
print("=" * 65)

print(
    "Classes tested:",
    sorted(found)
)

print(
    "Checkpoint validation accuracy:",
    checkpoint.get(
        "validation_accuracy"
    )
)

print(
    "Validation loss:",
    checkpoint.get(
        "validation_loss"
    )
)

print(
    "Balanced training:",
    checkpoint.get(
        "balanced_training"
    )
)

print(
    "Local cache:",
    checkpoint.get(
        "local_cache"
    )
)