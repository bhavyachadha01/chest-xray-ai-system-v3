import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]

CLASSES = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "opacity",
    "pneumothorax",
    "pleural_effusion",
    "nodule",
    "scarring"
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--fold",
    type=int,
    choices=[1, 2, 3, 4, 5],
    required=True
)

parser.add_argument(
    "--epochs",
    type=int,
    default=5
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
    "--seed",
    type=int,
    default=42
)

parser.add_argument(
    "--predict-only",
    action="store_true"
)

args = parser.parse_args()

# ============================================================
# PATHS
# ============================================================

OOF_DIR = (
    ROOT /
    "research_v4/caption/oof_guidance"
)

TRAIN_CSV = (
    OOF_DIR /
    f"fold_{args.fold}_train.csv"
)

HOLDOUT_CSV = (
    OOF_DIR /
    f"fold_{args.fold}_holdout.csv"
)

MODEL_DIR = (
    ROOT /
    "models/research_v4/oof_guidance"
)

PREDICTION_DIR = (
    OOF_DIR /
    "predictions"
)

HISTORY_DIR = (
    ROOT /
    "research_v4/results/oof_training"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PREDICTION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

HISTORY_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RUN_NAME = (
    f"aligned_oof_fold{args.fold}_"
    f"resnet50_weighted_bce_"
    f"seed{args.seed}_ep{args.epochs}"
)

MODEL_PATH = (
    MODEL_DIR /
    f"{RUN_NAME}.pth"
)

HISTORY_PATH = (
    HISTORY_DIR /
    f"{RUN_NAME}_history.csv"
)

PREDICTION_PATH = (
    PREDICTION_DIR /
    f"fold_{args.fold}_predictions.csv"
)

# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

torch.set_num_threads(
    args.threads
)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# ============================================================
# TRANSFORMS
# Same conventions as V4 classifier.
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomRotation(5),
    transforms.ColorJitter(
        brightness=0.08,
        contrast=0.08
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ============================================================
# DATASET
# ============================================================

class XRayDataset(Dataset):

    def __init__(
        self,
        csv_path,
        transform
    ):

        self.df = pd.read_csv(
            csv_path
        )

        self.transform = transform

        required = [
            "image_id",
            "report_file",
            "image_path"
        ] + CLASSES

        missing = [
            c for c in required
            if c not in self.df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns in {csv_path}: "
                f"{missing}"
            )

        self.df["image_id"] = (
            self.df["image_id"]
            .astype(str)
            .str.strip()
        )

        self.df["report_file"] = (
            self.df["report_file"]
            .astype(str)
            .str.strip()
        )

        if (
            self.df["image_id"]
            .duplicated()
            .any()
        ):
            raise ValueError(
                f"Duplicate image IDs: {csv_path}"
            )

        self.labels = (
            self.df[CLASSES]
            .to_numpy(
                dtype=np.float32
            )
        )

        if not np.isin(
            self.labels,
            [0, 1]
        ).all():

            raise ValueError(
                f"Invalid labels: {csv_path}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[index]

        image_path = Path(
            str(row["image_path"])
        )

        if not image_path.is_absolute():
            image_path = (
                ROOT /
                image_path
            )

        if not image_path.exists():
            raise FileNotFoundError(
                image_path
            )

        with Image.open(
            image_path
        ) as image:

            image = (
                self.transform(
                    image.convert("RGB")
                )
            )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.float32
        )

        return image, label

# ============================================================
# MODEL
# Exact DenseNet121 selective fine-tuning convention.
# ============================================================

def build_model():

    model = models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASSES)
    )

    # Freeze entire network first.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Match the V4 ResNet50 selective fine-tuning:
    # train layer4 + classification head.
    feature_blocks = [
        model.layer4
    ]

    feature_parameters = []

    for block in feature_blocks:

        for parameter in block.parameters():

            parameter.requires_grad = True

            feature_parameters.append(
                parameter
            )

    head = model.fc

    for parameter in head.parameters():
        parameter.requires_grad = True

    return (
        model,
        feature_parameters,
        head
    )

# ============================================================
# METRICS
# ============================================================

def validation_metrics(
    labels,
    probabilities
):

    aps = []
    aucs = []

    for index in range(
        len(CLASSES)
    ):

        y = labels[:, index]
        p = probabilities[:, index]

        if len(np.unique(y)) < 2:
            continue

        aps.append(
            average_precision_score(
                y,
                p
            )
        )

        aucs.append(
            roc_auc_score(
                y,
                p
            )
        )

    return {
        "macro_average_precision":
            float(np.mean(aps))
            if aps else float("nan"),

        "macro_AUROC":
            float(np.mean(aucs))
            if aucs else float("nan")
    }

# ============================================================
# LOAD DATA + LEAKAGE CHECK
# ============================================================

def load_datasets():

    if not TRAIN_CSV.exists():
        raise FileNotFoundError(
            TRAIN_CSV
        )

    if not HOLDOUT_CSV.exists():
        raise FileNotFoundError(
            HOLDOUT_CSV
        )

    train = XRayDataset(
        TRAIN_CSV,
        train_transform
    )

    holdout = XRayDataset(
        HOLDOUT_CSV,
        eval_transform
    )

    image_overlap = (
        set(train.df["image_id"])
        &
        set(holdout.df["image_id"])
    )

    study_overlap = (
        set(train.df["report_file"])
        &
        set(holdout.df["report_file"])
    )

    if image_overlap:
        raise ValueError(
            "OOF image leakage detected."
        )

    if study_overlap:
        raise ValueError(
            "OOF study leakage detected."
        )

    return train, holdout

# ============================================================
# HOLDOUT INFERENCE
# ============================================================

def predict_holdout(
    model,
    holdout_dataset
):

    loader = DataLoader(
        holdout_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    model.eval()

    probabilities = []

    with torch.inference_mode():

        for images, _ in loader:

            images = images.to(
                device
            )

            logits = model(
                images
            )

            probabilities.append(
                torch.sigmoid(
                    logits
                )
                .cpu()
                .numpy()
            )

    probabilities = (
        np.concatenate(
            probabilities,
            axis=0
        )
    )

    if probabilities.shape != (
        len(holdout_dataset),
        len(CLASSES)
    ):

        raise ValueError(
            "Unexpected OOF probability shape."
        )

    return probabilities

# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    holdout_dataset,
    probabilities
):

    output = holdout_dataset.df[
        [
            "image_id",
            "report_file"
        ]
    ].copy()

    output["oof_fold"] = (
        args.fold
    )

    for index, disease in enumerate(
        CLASSES
    ):

        output[
            f"{disease}_score"
        ] = probabilities[
            :,
            index
        ]

        # IMPORTANT:
        # This is only a structural support mask.
        # Real calibrated/threshold-based support
        # will be generated later.
        output[
            f"{disease}_support"
        ] = 1

    output["checkpoint"] = str(
        MODEL_PATH
    )

    output[
        "prediction_source"
    ] = (
        f"oof_fold_{args.fold}"
    )

    output.to_csv(
        PREDICTION_PATH,
        index=False
    )

    print(
        "Predictions saved:",
        PREDICTION_PATH
    )

# ============================================================
# PREDICT-ONLY MODE
# ============================================================

def prediction_only():

    _, holdout = load_datasets()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            MODEL_PATH
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    model, _, _ = build_model()

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True
    )

    model = model.to(
        device
    )

    probabilities = (
        predict_holdout(
            model,
            holdout
        )
    )

    save_predictions(
        holdout,
        probabilities
    )

    print(
        "\nPREDICT-ONLY COMPLETE"
    )

# ============================================================
# TRAIN
# ============================================================

def train():

    if MODEL_PATH.exists():

        raise FileExistsError(
            f"Refusing to overwrite: "
            f"{MODEL_PATH}"
        )

    if PREDICTION_PATH.exists():

        raise FileExistsError(
            f"Refusing to overwrite: "
            f"{PREDICTION_PATH}"
        )

    train_dataset, holdout_dataset = (
        load_datasets()
    )

    positives = (
        train_dataset.labels
        .sum(axis=0)
    )

    negatives = (
        len(train_dataset)
        - positives
    )

    if (
        positives == 0
    ).any():

        raise ValueError(
            "At least one fold training "
            "class has zero positives."
        )

    weights = np.clip(
        negatives
        /
        np.maximum(
            positives,
            1
        ),
        1,
        30
    )

    pos_weight = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    criterion = (
        nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=(
            torch.Generator()
            .manual_seed(
                args.seed
            )
        )
    )

    holdout_loader = DataLoader(
        holdout_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    model, feature_parameters, head = (
        build_model()
    )

    model = model.to(
        device
    )

    optimizer = torch.optim.Adam([
        {
            "params":
                feature_parameters,
            "lr":
                0.00002
        },
        {
            "params":
                head.parameters(),
            "lr":
                0.0002
        }
    ])

    print("=" * 80)
    print("OOF CLASSIFIER TRAINING")
    print("=" * 80)

    print("Fold:", args.fold)
    print("Device:", device)

    print(
        "Training images:",
        len(train_dataset)
    )

    print(
        "Training studies:",
        train_dataset.df[
            "report_file"
        ].nunique()
    )

    print(
        "Held-out images:",
        len(holdout_dataset)
    )

    print(
        "Held-out studies:",
        holdout_dataset.df[
            "report_file"
        ].nunique()
    )

    print(
        "Image leakage: 0"
    )

    print(
        "Study leakage: 0"
    )

    print("\nTraining positives:")

    for disease, count in zip(
        CLASSES,
        positives
    ):

        print(
            f"{disease:20s}: "
            f"{int(count)}"
        )

    history = []

    best_ap = -1.0

    for epoch in range(
        1,
        args.epochs + 1
    ):

        start = time.time()

        model.train()

        # Keep frozen BN layers fixed.
        for module in model.modules():

            if isinstance(
                module,
                nn.modules.batchnorm._BatchNorm
            ):

                if not any(
                    p.requires_grad
                    for p in module.parameters()
                ):

                    module.eval()

        total_loss = 0.0

        print(
            f"\nEPOCH "
            f"{epoch}/{args.epochs}"
        )

        for batch, (
            images,
            labels
        ) in enumerate(
            train_loader,
            1
        ):

            images = images.to(
                device
            )

            labels = labels.to(
                device
            )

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

            if not torch.isfinite(
                loss
            ):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5
            )

            optimizer.step()

            total_loss += (
                loss.item()
                * len(images)
            )

            if batch % 50 == 0:

                print(
                    f"Batch "
                    f"{batch}/"
                    f"{len(train_loader)}"
                )

        train_loss = (
            total_loss
            /
            len(train_dataset)
        )

        # --------------------------------------------
        # OOF holdout monitoring
        #
        # IMPORTANT:
        # This holdout is used to choose the fold
        # checkpoint. Its predictions remain OOF
        # relative to the fold's training studies.
        # --------------------------------------------

        model.eval()

        holdout_loss = 0.0

        labels_all = []
        probs_all = []

        with torch.inference_mode():

            for images, labels in (
                holdout_loader
            ):

                images = images.to(
                    device
                )

                labels = labels.to(
                    device
                )

                logits = model(
                    images
                )

                loss = criterion(
                    logits,
                    labels
                )

                holdout_loss += (
                    loss.item()
                    * len(images)
                )

                labels_all.append(
                    labels.cpu().numpy()
                )

                probs_all.append(
                    torch.sigmoid(
                        logits
                    )
                    .cpu()
                    .numpy()
                )

        holdout_loss /= (
            len(holdout_dataset)
        )

        labels_np = np.concatenate(
            labels_all
        )

        probs_np = np.concatenate(
            probs_all
        )

        metrics = validation_metrics(
            labels_np,
            probs_np
        )

        elapsed = (
            time.time() - start
        ) / 60

        record = {
            "epoch": epoch,
            "train_loss":
                train_loss,
            "holdout_loss":
                holdout_loss,
            "holdout_macro_AP":
                metrics[
                    "macro_average_precision"
                ],
            "holdout_macro_AUROC":
                metrics[
                    "macro_AUROC"
                ],
            "epoch_minutes":
                elapsed
        }

        history.append(
            record
        )

        pd.DataFrame(
            history
        ).to_csv(
            HISTORY_PATH,
            index=False
        )

        print(
            json.dumps(
                record,
                indent=2
            )
        )

        if (
            metrics[
                "macro_average_precision"
            ]
            > best_ap
        ):

            best_ap = (
                metrics[
                    "macro_average_precision"
                ]
            )

            torch.save({
                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "classes":
                    CLASSES,

                "architecture": "resnet50",

                "loss":
                    "weighted_bce",

                "sampling":
                    "standard",

                "oof_fold":
                    args.fold,

                "configuration":
                    vars(args),

                "training_csv":
                    str(TRAIN_CSV),

                "holdout_csv":
                    str(HOLDOUT_CSV),

                "selection_metric":
                    "holdout_macro_average_precision",

                "holdout_metrics":
                    metrics,

                "patient_level_independence_verified":
                    False
            }, MODEL_PATH)

            print(
                "BEST OOF CHECKPOINT SAVED:",
                MODEL_PATH
            )

    # ========================================================
    # LOAD BEST CHECKPOINT AND GENERATE REAL OOF SCORES
    # ========================================================

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True
    )

    model = model.to(
        device
    )

    probabilities = (
        predict_holdout(
            model,
            holdout_dataset
        )
    )

    save_predictions(
        holdout_dataset,
        probabilities
    )

    print("\n" + "=" * 80)
    print("OOF FOLD COMPLETE")
    print("=" * 80)

    print(
        "Fold:",
        args.fold
    )

    print(
        "Best macro AP:",
        best_ap
    )

    print(
        "Checkpoint:",
        MODEL_PATH
    )

    print(
        "Predictions:",
        PREDICTION_PATH
    )

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    if args.predict_only:
        prediction_only()

    else:
        train()



