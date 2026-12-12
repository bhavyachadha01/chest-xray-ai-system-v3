from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms

ROOT = Path(".").resolve()

CAPTION_DIR = ROOT / "research_v4/caption"
DATA_DIR = CAPTION_DIR / "data"

sys.path.insert(
    0,
    str(CAPTION_DIR)
)

from transformer_model import RadiologyTransformer

print("=" * 80)
print("TRANSFORMER ONE-SAMPLE SMOKE TEST")
print("=" * 80)

# ------------------------------------------------------------
# Keep this test lightweight
# ------------------------------------------------------------

torch.set_num_threads(1)

device = torch.device("cpu")

print("Device:", device)
print("CPU threads used:", 1)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

with open(
    DATA_DIR / "transformer_data_config.json",
    encoding="utf-8"
) as f:
    config = json.load(f)

VOCAB_SIZE = int(config["vocabulary_size"])
MAX_LENGTH = int(config["max_length"])
PAD_ID = int(config["pad_id"])
START_ID = int(config["start_id"])
END_ID = int(config["end_id"])

print("Vocabulary:", VOCAB_SIZE)
print("Sequence length:", MAX_LENGTH)

# ------------------------------------------------------------
# Load ONE training record
# ------------------------------------------------------------

df = pd.read_csv(
    DATA_DIR / "transformer_train.csv",
    nrows=1
)

tokens_array = np.load(
    DATA_DIR / "transformer_train_tokens.npy",
    mmap_mode="r"
)

if len(df) != 1:
    raise ValueError(
        "Could not load one training record."
    )

tokens_np = np.array(
    tokens_array[0],
    dtype=np.int64
)

if tokens_np.shape != (MAX_LENGTH,):
    raise ValueError(
        f"Unexpected token shape: {tokens_np.shape}"
    )

row = df.iloc[0]

image_path = Path(
    str(row["image_path"])
)

if not image_path.is_absolute():
    image_path = ROOT / image_path

if not image_path.exists():
    raise FileNotFoundError(
        image_path
    )

print("Image ID:", row["image_id"])
print("Image:", image_path)

# ------------------------------------------------------------
# Image preprocessing
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

with Image.open(image_path) as image:

    image_tensor = transform(
        image.convert("RGB")
    )

image_tensor = (
    image_tensor
    .unsqueeze(0)
    .to(device)
)

tokens = torch.tensor(
    tokens_np,
    dtype=torch.long
).unsqueeze(0).to(device)

print(
    "Image tensor:",
    tuple(image_tensor.shape)
)

print(
    "Token tensor:",
    tuple(tokens.shape)
)

# ------------------------------------------------------------
# Create model
#
# pretrained=False is intentional:
# this is only a structural/runtime test and avoids downloading
# or loading ImageNet weights unnecessarily.
# ------------------------------------------------------------

model = RadiologyTransformer(
    vocab_size=VOCAB_SIZE,
    pad_id=PAD_ID,
    d_model=256,
    nhead=4,
    num_layers=3,
    guided=False,
    pretrained=False
)

model = model.to(device)
model.eval()

# ------------------------------------------------------------
# Teacher-forcing input/target
# ------------------------------------------------------------

inputs = tokens[:, :-1]
targets = tokens[:, 1:]

print(
    "Decoder input:",
    tuple(inputs.shape)
)

print(
    "Target:",
    tuple(targets.shape)
)

# ------------------------------------------------------------
# ONE forward pass
# ------------------------------------------------------------

with torch.no_grad():

    logits = model(
        image_tensor,
        inputs
    )

expected_shape = (
    1,
    MAX_LENGTH - 1,
    VOCAB_SIZE
)

print(
    "Logits:",
    tuple(logits.shape)
)

print(
    "Expected:",
    expected_shape
)

if tuple(logits.shape) != expected_shape:

    raise ValueError(
        "Transformer output shape mismatch."
    )

# ------------------------------------------------------------
# Loss calculation
# ------------------------------------------------------------

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID
)

loss = criterion(
    logits.reshape(
        -1,
        VOCAB_SIZE
    ),
    targets.reshape(-1)
)

print(
    "Smoke-test loss:",
    float(loss.item())
)

if not torch.isfinite(loss):

    raise ValueError(
        "Non-finite loss detected."
    )

# ------------------------------------------------------------
# Verify encoder is frozen
# ------------------------------------------------------------

encoder_trainable = sum(
    p.numel()
    for p in model.encoder.parameters()
    if p.requires_grad
)

decoder_trainable = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(
    "Trainable encoder parameters:",
    encoder_trainable
)

print(
    "Total trainable parameters:",
    decoder_trainable
)

if encoder_trainable != 0:

    raise ValueError(
        "Encoder is unexpectedly trainable."
    )

print("\n" + "=" * 80)
print("TRANSFORMER SMOKE TEST PASSED")
print("=" * 80)

print("Image loading: PASS")
print("Token loading: PASS")
print("Forward pass: PASS")
print("Output dimensions: PASS")
print("Loss computation: PASS")
print("Frozen encoder: PASS")

print("\nNo backward pass was performed.")
print("No optimizer step was performed.")
print("No checkpoint was created.")
print("No training was started.")
