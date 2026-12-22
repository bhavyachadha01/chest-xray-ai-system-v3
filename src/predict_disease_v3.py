from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT = (
    ROOT
    / "models"
    / "research_v4"
    / "disease_classifier"
    / "densenet121_disease_v3_seed42.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASSES = [
    "NORMAL",
    "PNEUMONIA",
    "TUBERCULOSIS",
]

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

_model = None
_checkpoint = None


def get_disease_model_v3():

    global _model, _checkpoint

    if _model is not None:
        return _model, _checkpoint

    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Disease V3 checkpoint not found: {CHECKPOINT}"
        )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    classes = checkpoint.get(
        "classes",
        CLASSES
    )

    if list(classes) != CLASSES:
        raise ValueError(
            f"Unexpected disease classes: {classes}"
        )

    model = models.densenet121(
        weights=None
    )

    model.classifier = nn.Linear(
        model.classifier.in_features,
        len(CLASSES)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    _model = model
    _checkpoint = checkpoint

    return _model, _checkpoint


def prepare_image_v3(image_path):

    image = Image.open(
        Path(image_path)
    ).convert("RGB")

    return (
        _transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )


@torch.inference_mode()
def predict_disease_v3(image_path):

    model, checkpoint = (
        get_disease_model_v3()
    )

    image = prepare_image_v3(
        image_path
    )

    logits = model(image)

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    confidence, index = torch.max(
        probabilities,
        dim=0
    )

    index = int(index.item())
    confidence = float(confidence.item())

    probability_dict = {
        disease:
            float(probabilities[i].item())
        for i, disease
        in enumerate(CLASSES)
    }

    top_3 = sorted(
        probability_dict.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return {
        "disease":
            CLASSES[index],

        "confidence":
            confidence,

        "probabilities":
            probability_dict,

        "top_3":
            top_3,

        "validation_accuracy":
            checkpoint.get(
                "validation_accuracy"
            ),

        "validation_loss":
            checkpoint.get(
                "validation_loss"
            ),

        "balanced_training":
            checkpoint.get(
                "balanced_training",
                False
            ),

        "local_cache":
            checkpoint.get(
                "local_cache",
                False
            ),
    }