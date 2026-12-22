from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF
import torchxrayvision as xrv


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

_model = None


def get_anatomy_model():

    global _model

    if _model is not None:
        return _model

    model = (
        xrv.baseline_models
        .chestx_det
        .PSPNet()
    )

    model = model.to(DEVICE)
    model.eval()

    _model = model

    return _model


def prepare_image(image_path):

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    image = Image.open(
        path
    ).convert("L")

    image = TF.resize(
        image,
        [512, 512]
    )

    array = np.asarray(
        image,
        dtype=np.float32
    )

    # TorchXRayVision normalization.
    # Original grayscale pixels are 0-255.
    array = xrv.datasets.normalize(
        array,
        maxval=255
    )

    array = np.clip(
        array,
        -1024.0,
        1024.0
    ).astype(
        np.float32
    )

    tensor = torch.from_numpy(
        array
    ).float()

    tensor = (
        tensor
        .unsqueeze(0)
        .unsqueeze(0)
        .to(DEVICE)
    )

    return tensor


@torch.inference_mode()
def check_chest_xray_ood_v2(image_path):

    model = get_anatomy_model()

    image = prepare_image(
        image_path
    )

    output = model(image)

    probabilities = torch.sigmoid(
        output
    )[0]

    targets = list(
        model.targets
    )

    masks = {
        name: probabilities[index]
        for index, name
        in enumerate(targets)
    }

    required = [
        "Left Lung",
        "Right Lung",
    ]

    for name in required:

        if name not in masks:
            raise RuntimeError(
                f"Anatomy model missing target: {name}"
            )

    left_lung = masks[
        "Left Lung"
    ]

    right_lung = masks[
        "Right Lung"
    ]

    # Fraction of image predicted as lung.
    left_area = float(
        (left_lung > 0.5)
        .float()
        .mean()
        .item()
    )

    right_area = float(
        (right_lung > 0.5)
        .float()
        .mean()
        .item()
    )

    total_lung_area = (
        left_area
        + right_area
    )

    # Experimental conservative anatomical gate.
    MIN_LUNG_AREA = 0.015
    MIN_TOTAL_LUNG_AREA = 0.05

    bilateral_lungs = (
        left_area >= MIN_LUNG_AREA
        and
        right_area >= MIN_LUNG_AREA
    )

    sufficient_total = (
        total_lung_area
        >= MIN_TOTAL_LUNG_AREA
    )

    accepted = (
        bilateral_lungs
        and
        sufficient_total
    )

    if accepted:

        status = "accepted"

        reason = (
            "Pretrained chest anatomy model detected "
            "bilateral lung regions consistent with "
            "a chest radiograph."
        )

    else:

        status = "rejected"

        reason = (
            "Pretrained chest anatomy model did not "
            "detect sufficient bilateral lung anatomy. "
            "The image may be unsupported or non-chest."
        )

    return {
        "status": status,
        "accepted": accepted,
        "left_lung_area": left_area,
        "right_lung_area": right_area,
        "total_lung_area": total_lung_area,
        "reason": reason,
        "gate": "torchxrayvision_chest_anatomy_v2",
        "validated": False,
    }