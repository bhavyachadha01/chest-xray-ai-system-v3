from pathlib import Path
import pandas as pd
import torch
import json

ROOT = Path.cwd()

print("=" * 100)
print("TABLE 4 — FINAL MISSING BASELINE RECOVERY")
print("SEARCHING ALL EXISTING DENSENET121 AND EFFICIENTNET-B0 ARTIFACTS")
print("=" * 100)

targets = {
    "DenseNet121": ["densenet121", "densenet"],
    "EfficientNet-B0": ["efficientnet_b0", "efficientnet"],
}

extensions = {
    ".pth", ".pt", ".csv", ".json", ".npy", ".npz"
}

for model, aliases in targets.items():

    print("\n" + "=" * 100)
    print(model.upper())
    print("=" * 100)

    matches = []

    for p in ROOT.rglob("*"):

        if not p.is_file():
            continue

        if p.suffix.lower() not in extensions:
            continue

        text = str(p).lower()

        if any(alias in text for alias in aliases):
            matches.append(p)

    print(f"\nArtifacts found: {len(matches)}")

    # ------------------------------------------------------------
    # CHECKPOINTS
    # ------------------------------------------------------------

    print("\n--- CHECKPOINTS ---")

    checkpoints = [
        p for p in matches
        if p.suffix.lower() in [".pth", ".pt"]
    ]

    if not checkpoints:
        print("NONE FOUND")

    for p in checkpoints:

        print("\nFILE:", p.relative_to(ROOT))

        try:

            try:
                ckpt = torch.load(
                    p,
                    map_location="cpu",
                    weights_only=False
                )
            except TypeError:
                ckpt = torch.load(
                    p,
                    map_location="cpu"
                )

            if isinstance(ckpt, dict):

                print("Keys:", list(ckpt.keys()))

                for key in [
                    "architecture",
                    "loss",
                    "sampling",
                    "epoch",
                    "selection_metric",
                    "validation_loss",
                    "validation_metrics",
                    "configuration",
                ]:

                    if key in ckpt:

                        value = ckpt[key]

                        print(f"{key}: {value}")

        except Exception as e:
            print("Could not inspect:", e)

    # ------------------------------------------------------------
    # CSV FILES
    # ------------------------------------------------------------

    print("\n--- RESULT / HISTORY CSV FILES ---")

    csvs = [
        p for p in matches
        if p.suffix.lower() == ".csv"
    ]

    if not csvs:
        print("NONE FOUND")

    for p in csvs:

        print("\nFILE:", p.relative_to(ROOT))

        try:

            df = pd.read_csv(p)

            print("Columns:", list(df.columns))
            print("Rows:", len(df))

            # Only print compact files
            if len(df) <= 15 and len(df.columns) <= 20:
                print(df.to_string(index=False))

        except Exception as e:
            print("Could not read:", e)

    # ------------------------------------------------------------
    # ARRAYS
    # ------------------------------------------------------------

    print("\n--- SAVED VALIDATION ARRAYS ---")

    arrays = [
        p for p in matches
        if p.suffix.lower() in [".npy", ".npz"]
    ]

    if not arrays:
        print("NONE FOUND")

    for p in arrays:

        print(p.relative_to(ROOT))


print("\n" + "=" * 100)
print("RECOVERY SEARCH COMPLETE")
print("=" * 100)

print("""
WHAT WE ARE LOOKING FOR:

DenseNet121:
  aligned + weighted_bce + standard + validation

EfficientNet-B0:
  aligned + weighted_bce + standard + validation

Useful artifacts can be:
  checkpoint (.pth)
  validation summary (.csv)
  validation probabilities (.npy)
  validation labels (.npy)
  training history (.csv)

NO MODEL WAS TRAINED OR MODIFIED.
""")
