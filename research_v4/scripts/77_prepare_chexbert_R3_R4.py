import pandas as pd
from pathlib import Path

root = Path("research_v4")
cap = root / "results/caption"
out = root / "results/clinical_caption/chexbert_inputs"

out.mkdir(parents=True, exist_ok=True)

files = {
    "R3_generated":
        cap / "densenet_transformer_seed42_ep5_val_predictions.csv",
    "R4_generated":
        cap / "densenet_guided_transformer_seed42_ep5_val_predictions.csv",
    "reference":
        cap / "densenet_transformer_seed42_ep5_val_predictions.csv"
}

for name, path in files.items():

    df = pd.read_csv(path)

    if len(df) != 732:
        raise ValueError(f"{name}: {len(df)} rows")

    column = (
        "actual_impression"
        if name == "reference"
        else "generated_impression"
    )

    reports = pd.DataFrame({
        "Report Impression":
            df[column].fillna("").astype(str)
    })

    reports.to_csv(
        out / f"{name}.csv",
        index=False
    )

    print(name, len(reports))

print("CHEXBERT INPUTS READY")
