from pathlib import Path
import pandas as pd
import torch

ROOT = Path.cwd()
OUTPUT = ROOT / "research_v4/results"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("EXISTING PROJECT AUDIT")
print("=" * 65)

print("\nHARDWARE")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CPU threads:", torch.get_num_threads())

inventory = []

for folder in ["src", "models", "processed", "results"]:

    directory = ROOT / folder

    print("\n" + "=" * 65)
    print(folder.upper())
    print("=" * 65)

    if not directory.exists():
        print("Folder not found")
        continue

    for file in sorted(directory.rglob("*")):

        if file.is_file():

            size = file.stat().st_size

            print(
                f"{str(file.relative_to(ROOT)):65s} "
                f"{size / 1024:.2f} KB"
            )

            inventory.append({
                "file": str(file.relative_to(ROOT)),
                "size_bytes": size,
                "extension": file.suffix
            })

pd.DataFrame(inventory).to_csv(
    OUTPUT / "project_inventory.csv",
    index=False
)

print("\n" + "=" * 65)
print("MODEL CHECKPOINT INFORMATION")
print("=" * 65)

for file in sorted((ROOT / "models").glob("*.pth")):

    print("\nCheckpoint:", file.name)

    try:

        checkpoint = torch.load(
            file,
            map_location="cpu",
            weights_only=True
        )

        if isinstance(checkpoint, dict):

            print("Keys:", list(checkpoint.keys()))

            for key in [
                "epoch",
                "classes",
                "num_classes",
                "train_loss",
                "val_loss",
                "validation_loss",
                "vocab_size",
                "thresholds",
                "architecture"
            ]:

                if key in checkpoint:
                    print(f"{key}: {checkpoint[key]}")

        del checkpoint

    except Exception as error:
        print("Checkpoint inspection error:", error)

print("\n" + "=" * 65)
print("EXISTING CSV RESULT FILES")
print("=" * 65)

for file in sorted((ROOT / "results").rglob("*.csv")):

    try:
        df = pd.read_csv(file)

        print("\nFile:", file)
        print("Rows:", len(df))
        print("Columns:", df.columns.tolist())

    except Exception as error:
        print("Error:", error)

print("\nAudit completed.")
print("Saved:", OUTPUT / "project_inventory.csv")
