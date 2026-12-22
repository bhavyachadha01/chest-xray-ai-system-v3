import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from transformer_model import RadiologyTransformer


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "research_v4/caption/data"
MODEL_DIR = ROOT / "models/research_v4/caption"
RESULT_DIR = ROOT / "research_v4/results/caption"

VOCAB_PATH = ROOT / "data/vocab.json"

GUIDED_DIR = ROOT / "research_v4/caption/guided_v2"

STRICT_GUIDANCE_PATH = (
    ROOT /
    "research_v4/caption/oof_guidance/final/"
    "oof_classifier_guidance_supported.csv"
)

GUIDED_TRAIN_CSV = (
    GUIDED_DIR /
    "guided_transformer_train.csv"
)

GUIDED_TRAIN_TOKENS = (
    GUIDED_DIR /
    "guided_transformer_train_tokens.npy"
)

GUIDED_VAL_CSV = (
    GUIDED_DIR /
    "guided_transformer_val.csv"
)

GUIDED_VAL_TOKENS = (
    DATA_DIR /
    "transformer_val_tokens.npy"
)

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

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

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
    "--lr",
    type=float,
    default=0.0003
)

parser.add_argument(
    "--weight-decay",
    type=float,
    default=0.01
)

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

args = parser.parse_args()


# ============================================================
# CONFIGURATION
# ============================================================

VOCAB_SIZE = 1344

PAD_ID = 0
START_ID = 1
END_ID = 2

MAX_LENGTH = 40

D_MODEL = 256
NHEAD = 4
NUM_LAYERS = 3

GRAD_CLIP = 5.0


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

torch.set_num_threads(args.threads)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 80)
print("CLASSIFIER-GUIDED RADIOLOGY TRANSFORMER TRAINING")
print("=" * 80)

print("Device:", device)
print("Threads:", args.threads)
print("Epochs:", args.epochs)
print("Batch size:", args.batch_size)
print("Learning rate:", args.lr)
print("Weight decay:", args.weight_decay)
print("Seed:", args.seed)


# ============================================================
# VERIFY DATA CONFIGURATION
# ============================================================

config_path = (
    DATA_DIR /
    "transformer_data_config.json"
)

if not config_path.exists():
    raise FileNotFoundError(config_path)

with open(
    config_path,
    encoding="utf-8"
) as f:
    data_config = json.load(f)

assert data_config["vocabulary_size"] == VOCAB_SIZE
assert data_config["max_length"] == MAX_LENGTH
assert data_config["pad_id"] == PAD_ID
assert data_config["start_id"] == START_ID
assert data_config["end_id"] == END_ID


# ============================================================
# VERIFY VOCABULARY
# ============================================================

with open(
    VOCAB_PATH,
    encoding="utf-8-sig"
) as f:
    vocab = json.load(f)

word2idx = vocab["word2idx"]

if len(word2idx) != VOCAB_SIZE:
    raise ValueError(
        "Vocabulary size mismatch."
    )

assert word2idx["<pad>"] == PAD_ID
assert word2idx["<start>"] == START_ID
assert word2idx["<end>"] == END_ID


# ============================================================
# IMAGE TRANSFORM
# ============================================================

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ============================================================
# GUIDED DATASET
# ============================================================

class GuidedTransformerDataset(Dataset):

    def __init__(
        self,
        csv_path,
        token_path,
        strict_guidance_path=None
    ):

        self.df = pd.read_csv(csv_path)

        self.tokens = np.load(
            token_path,
            mmap_mode="r"
        )

        if len(self.df) != len(self.tokens):
            raise ValueError(
                f"CSV/token length mismatch: "
                f"{len(self.df)} vs {len(self.tokens)}"
            )

        if self.tokens.shape[1] != MAX_LENGTH:
            raise ValueError(
                "Unexpected token sequence length."
            )

        if "image_path" not in self.df.columns:
            raise ValueError(
                "image_path column missing."
            )

        if self.df["image_id"].duplicated().any():
            raise ValueError(
                "Duplicate image IDs."
            )

        score_columns = [
            f"{disease}_score"
            for disease in CLASSES
        ]

        support_columns = [
            f"{disease}_support"
            for disease in CLASSES
        ]

        # Training must use the corrected strict OOF guidance,
        # replacing any older guidance columns in the CSV.
        if strict_guidance_path is not None:

            guidance = pd.read_csv(
                strict_guidance_path
            )

            if guidance["image_id"].duplicated().any():
                raise ValueError(
                    "Duplicate strict-guidance image IDs."
                )

            required_guidance = (
                ["image_id"]
                + score_columns
                + support_columns
            )

            missing = [
                column
                for column in required_guidance
                if column not in guidance.columns
            ]

            if missing:
                raise ValueError(
                    f"Strict guidance missing: {missing}"
                )

            base = self.df.drop(
                columns=[
                    column
                    for column in (
                        score_columns
                        + support_columns
                    )
                    if column in self.df.columns
                ]
            )

            self.df = base.merge(
                guidance[required_guidance],
                on="image_id",
                how="left",
                validate="one_to_one"
            )

            if len(self.df) != len(self.tokens):
                raise ValueError(
                    "Strict-guidance merge changed row count."
                )

        missing = [
            column
            for column in (
                score_columns
                + support_columns
            )
            if column not in self.df.columns
        ]

        if missing:
            raise ValueError(
                f"Guidance columns missing: {missing}"
            )

        self.scores = self.df[
            score_columns
        ].to_numpy(
            dtype=np.float32
        )

        self.support = self.df[
            support_columns
        ].to_numpy(
            dtype=np.float32
        )

        if not np.isfinite(
            self.scores
        ).all():
            raise ValueError(
                "Non-finite guidance scores."
            )

        if (
            (self.scores < 0)
            | (self.scores > 1)
        ).any():
            raise ValueError(
                "Guidance scores outside [0,1]."
            )

        if not np.isin(
            self.support,
            [0, 1]
        ).all():
            raise ValueError(
                "Support mask must be binary."
            )

        print(
            f"Loaded {Path(csv_path).name}: "
            f"{len(self.df)} images"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = Path(
            str(row["image_path"])
        )

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        if not image_path.exists():
            raise FileNotFoundError(
                image_path
            )

        with Image.open(
            image_path
        ) as image:

            image = image.convert("RGB")

            image = image_transform(
                image
            )

        tokens = torch.tensor(
            np.array(
                self.tokens[index],
                dtype=np.int64
            ),
            dtype=torch.long
        )

        scores = torch.tensor(
            self.scores[index],
            dtype=torch.float32
        )

        support = torch.tensor(
            self.support[index],
            dtype=torch.float32
        )

        return (
            image,
            tokens,
            scores,
            support
        )



# ============================================================
# R5 MIMIC PRETRAINING DATA
# ============================================================

MIMIC_R5_CSV = (
    ROOT /
    "research_v4/caption/mimic_r5/mimic_r5_train.csv"
)

MIMIC_R5_TOKENS = (
    ROOT /
    "research_v4/caption/mimic_r5/mimic_r5_train_tokens.npy"
)


class MimicR5Dataset(Dataset):

    def __init__(self, csv_path, token_path):

        self.df = pd.read_csv(csv_path)

        self.tokens = np.load(
            token_path,
            mmap_mode="r"
        )

        if len(self.df) != len(self.tokens):
            raise ValueError(
                "MIMIC CSV/token length mismatch."
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = Path(str(row["image_path"]))

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image_transform(image)

        tokens = torch.tensor(
            np.array(
                self.tokens[index],
                dtype=np.int64
            ),
            dtype=torch.long
        )

        # MIMIC is used for language/image pretraining.
        # No Open-I classifier guidance is fabricated.
        scores = torch.zeros(
            len(CLASSES),
            dtype=torch.float32
        )

        support = torch.zeros(
            len(CLASSES),
            dtype=torch.float32
        )

        return image, tokens, scores, support


mimic_dataset = MimicR5Dataset(
    MIMIC_R5_CSV,
    MIMIC_R5_TOKENS
)

mimic_loader = DataLoader(
    mimic_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print(
    "Loaded MIMIC R5 pretraining images:",
    len(mimic_dataset)
)


# ============================================================
# DATA
# ============================================================

train_dataset = GuidedTransformerDataset(
    GUIDED_TRAIN_CSV,
    GUIDED_TRAIN_TOKENS,
    strict_guidance_path=STRICT_GUIDANCE_PATH
)

val_dataset = GuidedTransformerDataset(
    GUIDED_VAL_CSV,
    GUIDED_VAL_TOKENS
)

if len(train_dataset) != 3257:
    raise ValueError(
        f"Expected 3257 guided training images, "
        f"got {len(train_dataset)}"
    )

if len(val_dataset) != 732:
    raise ValueError(
        f"Expected 732 guided validation images, "
        f"got {len(val_dataset)}"
    )

train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# MODEL
# ============================================================

model = RadiologyTransformer(
    vocab_size=VOCAB_SIZE,
    pad_id=PAD_ID,
    d_model=D_MODEL,
    nhead=NHEAD,
    num_layers=NUM_LAYERS,
    guided=True,
    pretrained=True
)

model = model.to(device)


# ============================================================
# PARAMETER REPORT
# ============================================================

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nMODEL")
print("-" * 80)

print(
    "Total parameters:",
    f"{total_parameters:,}"
)

print(
    "Trainable parameters:",
    f"{trainable_parameters:,}"
)


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    [
        p
        for p in model.parameters()
        if p.requires_grad
    ],
    lr=args.lr,
    weight_decay=args.weight_decay
)


# ============================================================
# SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1
)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_epoch():

    model.train()

    total_loss = 0.0
    total_batches = 0

    for batch_index, (
        images,
        tokens,
        finding_scores,
        finding_support
    ) in enumerate(train_loader, 1):

        images = images.to(
            device,
            non_blocking=True
        )

        tokens = tokens.to(
            device,
            non_blocking=True
        )

        finding_scores = finding_scores.to(
            device,
            non_blocking=True
        )

        finding_support = finding_support.to(
            device,
            non_blocking=True
        )

        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            images,
            inputs,
            finding_scores=finding_scores,
            finding_support=finding_support
        )

        loss = criterion(
            logits.reshape(
                -1,
                VOCAB_SIZE
            ),
            targets.reshape(-1)
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite training loss."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        optimizer.step()

        total_loss += float(
            loss.item()
        )

        total_batches += 1

        if (
            batch_index == 1
            or batch_index % 100 == 0
            or batch_index == len(train_loader)
        ):

            print(
                f"  train batch "
                f"{batch_index}/"
                f"{len(train_loader)} "
                f"loss={loss.item():.4f}"
            )

    return (
        total_loss /
        max(total_batches, 1)
    )


# ============================================================
# VALIDATION FUNCTION
# ============================================================

@torch.no_grad()
def validate():

    model.eval()

    total_loss = 0.0
    total_batches = 0

    for (
        images,
        tokens,
        finding_scores,
        finding_support
    ) in val_loader:

        images = images.to(
            device,
            non_blocking=True
        )

        tokens = tokens.to(
            device,
            non_blocking=True
        )

        finding_scores = finding_scores.to(
            device,
            non_blocking=True
        )

        finding_support = finding_support.to(
            device,
            non_blocking=True
        )

        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]

        logits = model(
            images,
            inputs,
            finding_scores=finding_scores,
            finding_support=finding_support
        )

        loss = criterion(
            logits.reshape(
                -1,
                VOCAB_SIZE
            ),
            targets.reshape(-1)
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite validation loss."
            )

        total_loss += float(
            loss.item()
        )

        total_batches += 1

    return (
        total_loss /
        max(total_batches, 1)
    )


# ============================================================
# OUTPUT PATHS
# ============================================================

RUN_NAME = (
    f"densenet_guided_transformer_r5_"
    f"seed{args.seed}_ep{args.epochs}"
)

checkpoint_path = (
    MODEL_DIR /
    f"{RUN_NAME}.pth"
)

history_path = (
    RESULT_DIR /
    f"{RUN_NAME}_history.csv"
)

if checkpoint_path.exists():
    raise FileExistsError(
        f"Checkpoint already exists: "
        f"{checkpoint_path}"
    )



# ============================================================
# R5 STAGE 1 — MIMIC PRETRAINING
# ============================================================

print("\n" + "=" * 80)
print("R5 STAGE 1: MIMIC-CXR-RRG PRETRAINING")
print("=" * 80)

model.train()

for pretrain_epoch in range(1, 4):

    total_loss = 0.0
    total_batches = 0

    print(f"\nMIMIC PRETRAIN EPOCH {pretrain_epoch}/3")

    for batch_index, (
        images,
        tokens,
        finding_scores,
        finding_support
    ) in enumerate(mimic_loader, 1):

        images = images.to(device)
        tokens = tokens.to(device)
        finding_scores = finding_scores.to(device)
        finding_support = finding_support.to(device)

        inputs = tokens[:, :-1]
        targets = tokens[:, 1:]

        optimizer.zero_grad(set_to_none=True)

        logits = model(
            images,
            inputs,
            finding_scores=finding_scores,
            finding_support=finding_support
        )

        loss = criterion(
            logits.reshape(-1, VOCAB_SIZE),
            targets.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        optimizer.step()

        total_loss += float(loss.item())
        total_batches += 1

        if batch_index % 100 == 0:
            print(
                f"  MIMIC batch {batch_index}/"
                f"{len(mimic_loader)} "
                f"loss={loss.item():.4f}"
            )

    print(
        "MIMIC epoch loss:",
        total_loss / max(total_batches, 1)
    )

print("\nMIMIC pretraining complete.")
print("Starting Open-I guided fine-tuning.")


# ============================================================
# TRAIN
# ============================================================

best_val_loss = float("inf")

history = []

for epoch in range(
    1,
    args.epochs + 1
):

    print("\n" + "=" * 80)
    print(
        f"EPOCH {epoch}/{args.epochs}"
    )
    print("=" * 80)

    train_loss = train_epoch()

    val_loss = validate()

    scheduler.step(
        val_loss
    )

    lr = optimizer.param_groups[0]["lr"]

    improved = (
        val_loss < best_val_loss
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "learning_rate": lr,
        "best_checkpoint": improved
    })

    pd.DataFrame(
        history
    ).to_csv(
        history_path,
        index=False
    )

    print(
        f"\nEpoch {epoch}: "
        f"train_loss={train_loss:.6f} "
        f"val_loss={val_loss:.6f} "
        f"lr={lr:.8f}"
    )

    if improved:

        best_val_loss = val_loss

        checkpoint = {
            "epoch": epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "vocab_size":
                VOCAB_SIZE,

            "pad_id":
                PAD_ID,

            "start_id":
                START_ID,

            "end_id":
                END_ID,

            "max_length":
                MAX_LENGTH,

            "d_model":
                D_MODEL,

            "nhead":
                NHEAD,

            "num_layers":
                NUM_LAYERS,

            "guided":
                True,

            "guidance_source":
                "strict_study_grouped_oof_resnet50",

            "support_threshold_source":
                "aligned_validation_maximum_f1",

            "seed":
                args.seed,

            "train_loss":
                train_loss,

            "validation_loss":
                val_loss
        }

        torch.save(
            checkpoint,
            checkpoint_path
        )

        print(
            "Saved best checkpoint:",
            checkpoint_path
        )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 80)
print("TRAINING COMPLETE")
print("=" * 80)

print(
    "Best validation loss:",
    best_val_loss
)

print(
    "Checkpoint:",
    checkpoint_path
)

print(
    "History:",
    history_path
)

print(
    "\nIMPORTANT:"
)

print(
    "Teacher-forced validation loss does not "
    "establish clinical caption quality."
)

print(
    "Run generation/evaluation separately "
    "before drawing conclusions about caption collapse."
)
