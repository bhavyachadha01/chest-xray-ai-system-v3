from pathlib import Path
import torch
import json
import pandas as pd
from datetime import datetime

ROOT = Path(".")
OUT = Path("research_v4/results")
OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = [
    Path("models/best_model.pth"),
    Path("models/best_attention_model.pth")
]

print("=" * 90)
print("TASK 24B — HISTORICAL CAPTION CHECKPOINT PROVENANCE AUDIT")
print("=" * 90)

rows = []

for path in CHECKPOINTS:

    print("\n" + "-" * 90)
    print("CHECKPOINT:", path)
    print("-" * 90)

    if not path.exists():

        print("STATUS: MISSING")

        rows.append({
            "checkpoint": str(path),
            "exists": False,
            "size_bytes": None,
            "modified_time": None,
            "checkpoint_type": "",
            "keys": "",
            "epoch": None,
            "validation_loss": None
        })

        continue

    stat = path.stat()

    print("STATUS: FOUND")
    print("Size:", stat.st_size)

    modified = datetime.fromtimestamp(
        stat.st_mtime
    ).isoformat()

    print("Modified:", modified)

    try:

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

        print(
            "Loaded object type:",
            type(checkpoint).__name__
        )

        keys = []

        epoch = None
        val_loss = None

        if isinstance(checkpoint, dict):

            keys = list(checkpoint.keys())

            print("Top-level keys:")
            print(keys)

            for candidate in [
                "epoch",
                "best_epoch"
            ]:

                if candidate in checkpoint:
                    epoch = checkpoint[candidate]
                    break

            for candidate in [
                "val_loss",
                "validation_loss",
                "best_val_loss"
            ]:

                if candidate in checkpoint:
                    val_loss = checkpoint[candidate]
                    break

            print("Recovered epoch:", epoch)
            print(
                "Recovered validation loss:",
                val_loss
            )

            state_candidates = [
                "model_state_dict",
                "state_dict",
                "model"
            ]

            state = None

            for candidate in state_candidates:

                if candidate in checkpoint:

                    possible = checkpoint[candidate]

                    if isinstance(possible, dict):
                        state = possible
                        break

            if state is None:

                # Check whether checkpoint itself
                # looks like a raw state_dict.
                if (
                    len(checkpoint) > 0
                    and all(
                        isinstance(k, str)
                        for k in checkpoint.keys()
                    )
                ):
                    state = checkpoint

            if state is not None:

                state_keys = list(
                    state.keys()
                )

                print(
                    "State entries:",
                    len(state_keys)
                )

                print(
                    "First state keys:",
                    state_keys[:15]
                )

                attention_markers = [
                    k for k in state_keys
                    if "attention" in k.lower()
                ]

                lstm_markers = [
                    k for k in state_keys
                    if "lstm" in k.lower()
                ]

                print(
                    "Attention-related keys:",
                    len(attention_markers)
                )

                print(
                    "LSTM-related keys:",
                    len(lstm_markers)
                )

        rows.append({
            "checkpoint": str(path),
            "exists": True,
            "size_bytes": stat.st_size,
            "modified_time": modified,
            "checkpoint_type":
                type(checkpoint).__name__,
            "keys":
                " | ".join(map(str, keys)),
            "epoch": epoch,
            "validation_loss": val_loss
        })

    except Exception as e:

        print(
            "CHECKPOINT INSPECTION ERROR:",
            type(e).__name__,
            str(e)
        )

        rows.append({
            "checkpoint": str(path),
            "exists": True,
            "size_bytes": stat.st_size,
            "modified_time": modified,
            "checkpoint_type":
                "LOAD_ERROR",
            "keys": "",
            "epoch": None,
            "validation_loss": None
        })

# ============================================================
# HISTORICAL PREDICTION TIMESTAMP
# ============================================================

prediction = Path(
    "results/generated_reports/test_predictions.csv"
)

print("\n" + "=" * 90)
print("HISTORICAL PREDICTION FILE")
print("=" * 90)

if prediction.exists():

    stat = prediction.stat()

    print("FOUND:", prediction)
    print("Size:", stat.st_size)

    print(
        "Modified:",
        datetime.fromtimestamp(
            stat.st_mtime
        ).isoformat()
    )

    df = pd.read_csv(prediction)

    print("Rows:", len(df))

    print(
        "Unique generated impressions:",
        df["generated_impression"]
        .fillna("")
        .astype(str)
        .nunique()
    )

else:

    print("NOT FOUND")

# ============================================================
# SEARCH GENERATION SCRIPTS
# ============================================================

print("\n" + "=" * 90)
print("GENERATION SCRIPT STATUS")
print("=" * 90)

scripts = [
    Path("src/generate_caption.py"),
    Path("src/generate_attention_caption.py"),
    Path("src/evaluate_model.py")
]

for script in scripts:

    print(
        script,
        "FOUND" if script.exists() else "MISSING"
    )

    if script.exists():

        print(
            "Modified:",
            datetime.fromtimestamp(
                script.stat().st_mtime
            ).isoformat()
        )

# ============================================================
# SAVE INVENTORY
# ============================================================

inventory = pd.DataFrame(rows)

inventory.to_csv(
    OUT /
    "historical_caption_checkpoint_inventory.csv",
    index=False
)

print("\n" + "=" * 90)
print("TASK 24B COMPLETE")
print("=" * 90)

print(
    "Checkpoint inspection only."
)
print(
    "No inference was performed."
)
print(
    "No training was started."
)
print(
    "No checkpoint was modified."
)
print(
    "Do not infer historical model identity "
    "from timestamps alone."
)
