from pathlib import Path
import hashlib
import json

ROOT = Path(".")
OUT = Path("research_v4/results/FINAL_RESULTS")
OUT.mkdir(parents=True, exist_ok=True)

important = [
    Path("app.py"),
    Path("requirements_final.txt"),
    Path("requirements_clinical_final.txt"),
    Path("models/research_v4/aligned_resnet50_weighted_bce_standard_seed42_ep5.pth"),
    Path("models/research_v4/caption/densenet_guided_transformer_seed42_ep5.pth"),
    Path("research_v4/results/FINAL_MODEL_FREEZE.json"),
    Path("research_v4/results/FINAL_RESULTS/MASTER_FINAL_RESULTS.csv"),
    Path("research_v4/results/FINAL_RESULTS/KEY_FINAL_RESULTS.csv"),
    Path("research_v4/results/nih_external/nih_external_summary.csv"),
    Path("src/predict_disease.py"),
    Path("src/predict_guided_report.py"),
]

records = []

for p in important:

    exists = p.exists()

    record = {
        "path": str(p),
        "exists": exists
    }

    if exists and p.is_file():

        record["size_bytes"] = p.stat().st_size

        h = hashlib.sha256()

        with open(p, "rb") as f:
            for chunk in iter(
                lambda: f.read(1024 * 1024),
                b""
            ):
                h.update(chunk)

        record["sha256"] = h.hexdigest()

    records.append(record)

with open(
    OUT / "FINAL_ARTIFACT_INVENTORY.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(records, f, indent=2)

print("=" * 75)
print("FINAL ARTIFACT INVENTORY")
print("=" * 75)

for r in records:
    print(
        "OK" if r["exists"] else "MISSING",
        r["path"]
    )

if not all(r["exists"] for r in records):
    raise SystemExit(
        "STOP: required final artifact missing."
    )

print("\nALL CRITICAL FINAL ARTIFACTS PRESENT")
