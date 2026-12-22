from pathlib import Path

import numpy as np
import torch
import torchxrayvision as xrv
from PIL import Image
from torchvision import transforms


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

_model = None


def get_model():

    global _model

    if _model is None:

        _model = xrv.models.DenseNet(
            weights="densenet121-res224-all"
        )

        _model = _model.to(DEVICE)
        _model.eval()

    return _model


def prepare_image(image_path):

    image = Image.open(
        Path(image_path)
    ).convert("L")

    image = np.asarray(
        image,
        dtype=np.float32
    )

    image = xrv.datasets.normalize(
        image,
        255
    )

    image = image[None, :, :]

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224),
    ])

    image = transform(image)

    return (
        torch.from_numpy(image)
        .unsqueeze(0)
        .float()
        .to(DEVICE)
    )


@torch.inference_mode()
def predict_xrv_findings(image_path):

    model = get_model()

    image = prepare_image(image_path)

    output = model(image)[0].cpu().numpy()

    results = []

    for name, score in zip(
        model.pathologies,
        output
    ):

        results.append({
            "finding": str(name),
            "score": float(score),
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results


def format_xrv_findings(image_path, top_n=8):

    results = predict_xrv_findings(
        image_path
    )

    lines = [
        "PRETRAINED MULTI-DATASET CXR MODEL",
        "",
    ]

    for item in results[:top_n]:

        lines.append(
            f"{item['finding']}: "
            f"{item['score'] * 100:.2f}%"
        )

    lines += [
        "",
        "These are pretrained model scores, "
        "not confirmed diagnoses."
    ]

    return "\n".join(lines)