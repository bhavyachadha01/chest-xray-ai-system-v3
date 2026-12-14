from pathlib import Path
import json
import re
import sys
import platform

ROOT = Path.cwd()

CHECKPOINT_NAME = "aligned_resnet50_weighted_bce_standard_seed42_ep5.pth"

CLASS_NAMES = [
    "Atelectasis",
    "Cardiomegaly",
    "Emphysema",
    "Opacity",
    "Pneumothorax",
    "Pleural Effusion",
    "Nodule",
    "Scarring",
]

def title(text):
    print("\n" + "=" * 100)
    print(text)
    print("=" * 100)

def subtitle(text):
    print("\n" + "-" * 100)
    print(text)
    print("-" * 100)

def find_files(name):
    try:
        return list(ROOT.rglob(name))
    except Exception:
        return []

def find_matching(pattern):
    try:
        return list(ROOT.rglob(pattern))
    except Exception:
        return []

title(
    "RESEARCH PAPER EVIDENCE — TABLE 3\n"
    "FINAL SELECTED CLASSIFIER CONFIGURATION — ALIGNED RESNET50"
)

print("\nPurpose:")
print("Recover the exact architecture, training configuration, preprocessing,")
print("checkpoint metadata and reproducibility information for the final classifier.")

# ============================================================================
# A. FINAL CHECKPOINT
# ============================================================================

subtitle("TABLE 3A — FINAL SELECTED CHECKPOINT")

checkpoint_candidates = find_files(CHECKPOINT_NAME)

if checkpoint_candidates:
    checkpoint_path = checkpoint_candidates[0]

    print("Checkpoint found       : YES")
    print("Checkpoint name        :", checkpoint_path.name)
    print("Checkpoint path        :", checkpoint_path)
    print(
        "Checkpoint size (MB)   :",
        round(checkpoint_path.stat().st_size / (1024 * 1024), 2)
    )
else:
    checkpoint_path = None

    print("Checkpoint found       : NO")
    print("Expected checkpoint    :", CHECKPOINT_NAME)

# ============================================================================
# B. KNOWN EXPERIMENT IDENTITY
# ============================================================================

subtitle("TABLE 3B — FINAL CLASSIFIER EXPERIMENT IDENTITY")

print("Architecture            : ResNet50")
print("Task                    : Multi-label chest X-ray finding classification")
print("Number of classes       : 8")
print("Output interpretation   : Independent sigmoid scores")
print("Loss                    : Weighted Binary Cross-Entropy")
print("Sampling strategy       : Standard sampling")
print("Random seed             : 42")
print("Selected epoch          : 5")
print("Experiment alignment    : Common aligned classifier/caption partition")

# ============================================================================
# C. CLASS ORDER
# ============================================================================

subtitle("TABLE 3C — FINAL CLASS ORDER")

for i, cls in enumerate(CLASS_NAMES, start=1):
    print(f"{i}. {cls}")

# ============================================================================
# D. SEARCH CONFIG / TRAINING FILES
# ============================================================================

subtitle("TABLE 3D — TRAINING SCRIPT / CONFIGURATION SOURCES")

possible_scripts = []

for pattern in [
    "*aligned*train*classifier*.py",
    "*train*aligned*classifier*.py",
    "*aligned*classifier*.py",
    "*train_classifier*.py",
]:
    possible_scripts.extend(find_matching(pattern))

# Remove duplicates
unique_scripts = []
seen = set()

for p in possible_scripts:
    if p not in seen:
        seen.add(p)
        unique_scripts.append(p)

if unique_scripts:
    for p in unique_scripts[:20]:
        print(p.relative_to(ROOT))
else:
    print("No matching training script automatically found.")

# ============================================================================
# E. EXTRACT RELEVANT LINES FROM TRAINING CODE
# ============================================================================

subtitle("TABLE 3E — HYPERPARAMETERS RECOVERED FROM SOURCE CODE")

keywords = [
    "batch_size",
    "batch-size",
    "learning_rate",
    "lr=",
    "weight_decay",
    "optimizer",
    "Adam",
    "AdamW",
    "SGD",
    "epochs",
    "seed",
    "clip_grad",
    "gradient",
    "pos_weight",
    "weighted_bce",
    "resnet50",
    "Resize",
    "RandomCrop",
    "CenterCrop",
    "Normalize",
    "RandomRotation",
    "ColorJitter",
    "num_workers",
    "threads",
    "macro_ap",
    "average_precision",
    "best",
]

interesting_lines = []

for script in unique_scripts:

    try:
        text = script.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        lines = text.splitlines()

        matches = []

        for lineno, line in enumerate(lines, start=1):

            stripped = line.strip()

            if not stripped:
                continue

            if any(
                key.lower() in stripped.lower()
                for key in keywords
            ):
                matches.append(
                    (lineno, stripped)
                )

        if matches:
            interesting_lines.append(
                (script, matches)
            )

    except Exception:
        pass

if interesting_lines:

    for script, matches in interesting_lines:

        print("\nSOURCE:", script.relative_to(ROOT))

        for lineno, line in matches[:100]:
            print(f"L{lineno}: {line}")

else:
    print("No hyperparameter lines automatically recovered.")

# ============================================================================
# F. CHECKPOINT METADATA
# ============================================================================

subtitle("TABLE 3F — CHECKPOINT METADATA")

if checkpoint_path:

    try:
        import torch

        try:
            obj = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False
            )
        except TypeError:
            obj = torch.load(
                checkpoint_path,
                map_location="cpu"
            )

        print("Checkpoint loaded       : YES")
        print("Checkpoint object type  :", type(obj).__name__)

        if isinstance(obj, dict):

            print("\nTop-level checkpoint keys:")

            for key in obj.keys():
                print(" -", key)

            metadata_keys = [
                "epoch",
                "backbone",
                "architecture",
                "model_name",
                "loss",
                "loss_name",
                "sampling",
                "sampling_strategy",
                "seed",
                "batch_size",
                "lr",
                "learning_rate",
                "weight_decay",
                "best_metric",
                "best_val_metric",
                "best_val_ap",
                "macro_ap",
                "classes",
                "class_names",
                "num_classes",
                "pos_weight",
                "pos_weights",
                "image_size",
            ]

            print("\nRecoverable metadata:")

            found_any = False

            for key in metadata_keys:

                if key in obj:

                    value = obj[key]

                    if hasattr(value, "tolist"):
                        value = value.tolist()

                    print(
                        f"{key:25s}: {value}"
                    )

                    found_any = True

            if not found_any:
                print(
                    "No standard hyperparameter metadata keys "
                    "were stored in checkpoint."
                )

        else:
            print(
                "Checkpoint is not a metadata dictionary."
            )

    except Exception as e:

        print("Checkpoint inspection failed:")
        print(type(e).__name__, str(e))

else:
    print("Checkpoint unavailable.")

# ============================================================================
# G. PARAMETER COUNTS
# ============================================================================

subtitle("TABLE 3G — RESNET50 PARAMETER COUNTS")

try:
    import torch
    import torchvision

    model = torchvision.models.resnet50(weights=None)

    in_features = model.fc.in_features

    model.fc = torch.nn.Linear(
        in_features,
        8
    )

    state = None

    if checkpoint_path:

        try:
            obj = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False
            )
        except TypeError:
            obj = torch.load(
                checkpoint_path,
                map_location="cpu"
            )

        if isinstance(obj, dict):

            for key in [
                "model_state_dict",
                "state_dict",
                "model",
            ]:

                if key in obj and isinstance(obj[key], dict):
                    state = obj[key]
                    break

            if state is None:

                if all(
                    isinstance(k, str)
                    for k in obj.keys()
                ):
                    tensor_values = [
                        v for v in obj.values()
                        if hasattr(v, "shape")
                    ]

                    if tensor_values:
                        state = obj

    if state is not None:

        cleaned = {}

        for key, value in state.items():

            new_key = key

            for prefix in [
                "module.",
                "model.",
                "backbone.",
            ]:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]

            cleaned[new_key] = value

        try:
            model.load_state_dict(
                cleaned,
                strict=False
            )

            print("Checkpoint weights      : inspected")

        except Exception as e:
            print(
                "Checkpoint weight mapping:",
                "could not fully reconstruct"
            )
            print("Reason                  :", str(e)[:200])

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_now = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("ResNet50 output classes : 8")
    print("FC input features       :", in_features)
    print("Total parameters        :", f"{total_params:,}")

    print(
        "\nNOTE: Trainable/frozen parameter counts depend on the "
        "actual fine-tuning configuration."
    )

    print(
        "Do not use the default reconstructed model's trainable count "
        "as the paper value unless the source code confirms which "
        "layers were frozen."
    )

except Exception as e:

    print("Parameter inspection failed:")
    print(type(e).__name__, str(e))

# ============================================================================
# H. PREPROCESSING SEARCH
# ============================================================================

subtitle("TABLE 3H — IMAGE PREPROCESSING AND AUGMENTATION")

preprocess_terms = [
    "Resize",
    "RandomCrop",
    "CenterCrop",
    "RandomRotation",
    "ColorJitter",
    "Normalize",
    "RandomHorizontalFlip",
    "RandomVerticalFlip",
]

preprocess_found = False

for script in unique_scripts:

    try:
        lines = script.read_text(
            encoding="utf-8",
            errors="ignore"
        ).splitlines()

        matches = []

        for lineno, line in enumerate(lines, start=1):

            if any(
                term.lower() in line.lower()
                for term in preprocess_terms
            ):

                matches.append(
                    (lineno, line.strip())
                )

        if matches:

            preprocess_found = True

            print("\nSOURCE:", script.relative_to(ROOT))

            for lineno, line in matches:
                print(f"L{lineno}: {line}")

    except Exception:
        pass

if not preprocess_found:

    print("Exact preprocessing code was not automatically located.")

print("\nExpected ImageNet normalization, if confirmed by source:")
print("Mean                    : [0.485, 0.456, 0.406]")
print("Standard deviation      : [0.229, 0.224, 0.225]")
print(
    "IMPORTANT              : Treat these as confirmed only "
    "if the actual source/checkpoint configuration matches."
)

# ============================================================================
# I. MODEL-SELECTION RULE SEARCH
# ============================================================================

subtitle("TABLE 3I — VALIDATION-BASED MODEL SELECTION RULE")

selection_terms = [
    "macro_ap",
    "average_precision",
    "best_metric",
    "best_score",
    "best_val",
    "save",
]

selection_found = False

for script in unique_scripts:

    try:
        lines = script.read_text(
            encoding="utf-8",
            errors="ignore"
        ).splitlines()

        matches = []

        for lineno, line in enumerate(lines, start=1):

            lower = line.lower()

            if any(
                term in lower
                for term in selection_terms
            ):

                matches.append(
                    (lineno, line.strip())
                )

        if matches:

            selection_found = True

            print("\nSOURCE:", script.relative_to(ROOT))

            for lineno, line in matches[:50]:
                print(f"L{lineno}: {line}")

    except Exception:
        pass

if not selection_found:
    print("Model-selection rule not automatically recovered.")

print(
    "\nResearch requirement: checkpoint selection must use "
    "VALIDATION evidence only."
)

# ============================================================================
# J. SOFTWARE ENVIRONMENT
# ============================================================================

subtitle("TABLE 3J — REPRODUCIBILITY ENVIRONMENT")

print("Python version          :", platform.python_version())
print("Operating system        :", platform.platform())

try:
    import torch

    print("PyTorch version         :", torch.__version__)
    print("CUDA available          :", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("CUDA version            :", torch.version.cuda)
        print(
            "GPU                     :",
            torch.cuda.get_device_name(0)
        )
    else:
        print("Training device         : CPU")

except Exception as e:
    print("PyTorch                 : unavailable", e)

try:
    import torchvision
    print("Torchvision version     :", torchvision.__version__)
except Exception as e:
    print("Torchvision             : unavailable", e)

# ============================================================================
# K. FINAL PAPER CONFIGURATION SUMMARY
# ============================================================================

subtitle("TABLE 3K — FINAL PAPER CONFIGURATION SUMMARY")

print("Selected classifier     : Aligned ResNet50")
print("Task                    : 8-label multi-label classification")
print("Loss                    : Weighted Binary Cross-Entropy")
print("Sampling                : Standard")
print("Seed                    : 42")
print("Selected epoch          : 5")
print("Final checkpoint        :", CHECKPOINT_NAME)
print("Threshold source        : Validation data only")
print("Final-test tuning       : PROHIBITED")
print("NIH external tuning     : PROHIBITED")

title(
    "TABLE 3 EXTRACTION COMPLETE\n"
    "FINAL SELECTED CLASSIFIER CONFIGURATION — ALIGNED RESNET50"
)
