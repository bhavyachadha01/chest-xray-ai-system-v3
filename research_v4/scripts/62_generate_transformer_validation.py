import sys
from pathlib import Path
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research_v4/caption"))

from generate_transformer import TransformerInference

DATA = ROOT / "research_v4/caption/data"
OUT = ROOT / "research_v4/results/caption_comparison"

OUT.mkdir(parents=True, exist_ok=True)

INPUT = DATA / "transformer_val.csv"
OUTPUT = OUT / "transformer_val_predictions.csv"

CHECKPOINT = (
    ROOT /
    "models/research_v4/caption/densenet_transformer_seed42_ep5.pth"
)

print("=" * 80)
print("INDEPENDENT TRANSFORMER — FULL VALIDATION GENERATION")
print("=" * 80)

if not INPUT.exists():
    raise FileNotFoundError(INPUT)

if not CHECKPOINT.exists():
    raise FileNotFoundError(CHECKPOINT)

df = pd.read_csv(INPUT)

required = [
    "image_id",
    "report_file",
    "image_path",
    "impression"
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["image_id"].duplicated().any():
    raise ValueError("Duplicate validation image IDs.")

if OUTPUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing predictions: {OUTPUT}"
    )

inference = TransformerInference(
    checkpoint_path=CHECKPOINT,
    threads=2
)

print("Device:", inference.device)
print("Checkpoint epoch:", inference.checkpoint["epoch"])
print("Validation images:", len(df))

results = []
failures = []

for i, row in enumerate(df.itertuples(index=False), 1):

    image_path = Path(str(row.image_path))

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    try:
        if not image_path.exists():
            raise FileNotFoundError(str(image_path))

        prediction = inference.generate_report(
            image_path
        )

        results.append({
            "image_id": str(row.image_id),
            "report_file": str(row.report_file),
            "actual_impression": str(row.impression),
            "generated_impression": str(prediction),
            "generation_status": "success"
        })

    except Exception as exc:
        failures.append({
            "image_id": str(row.image_id),
            "error": repr(exc)
        })

    if i == 1 or i % 25 == 0 or i == len(df):
        print(
            f"Processed {i}/{len(df)} | "
            f"Successful: {len(results)} | "
            f"Failed: {len(failures)}",
            flush=True
        )

if failures:
    pd.DataFrame(failures).to_csv(
        OUT / "transformer_val_generation_failures.csv",
        index=False
    )

if len(results) != len(df):
    raise RuntimeError(
        f"Incomplete generation: "
        f"{len(results)}/{len(df)}. "
        "Partial predictions were not saved as final."
    )

result_df = pd.DataFrame(results)

if result_df["image_id"].duplicated().any():
    raise ValueError("Duplicate generated predictions.")

result_df.to_csv(
    OUTPUT,
    index=False
)

print("\n" + "=" * 80)
print("TRANSFORMER VALIDATION GENERATION COMPLETE")
print("=" * 80)

print("Images generated:", len(result_df))
print("Failures:", len(failures))
print("Unique captions:",
      result_df["generated_impression"].nunique())

print("Saved:", OUTPUT)
print("No training was performed.")
print("Test data was not accessed.")
