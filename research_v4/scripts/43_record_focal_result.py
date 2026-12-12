from pathlib import Path
import pandas as pd
import json

OUT = Path("research_v4/results")
OUT.mkdir(parents=True, exist_ok=True)

result = {
    "experiment": "densenet121_focal_standard_seed42_ep5",
    "backbone": "densenet121",
    "loss": "focal",
    "sampling": "standard",
    "epochs": 5,
    "best_epoch": 4,
    "validation_images": 364,
    "threshold": 0.5,
    "validation_loss": 0.03304545634559223,
    "micro_F1": 0.33519553072625696,
    "macro_F1": 0.22125448564593303,
    "macro_AUROC": 0.7612638078595979,
    "macro_average_precision": 0.27729410256570386,
    "macro_brier": 0.1314845895394683,
    "test_accessed": False,
    "status": "VALIDATION_COMPLETE"
}

pd.DataFrame([result]).to_csv(
    OUT / "v4_classifier_experiment_summary.csv",
    index=False
)

with open(
    OUT / "v4_focal_verified_result.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(result, f, indent=2)

registry_path = OUT / "research_evidence_registry.csv"

if registry_path.exists():

    registry = pd.read_csv(registry_path)

    mask = (
        registry["task"]
        .astype(str)
        .eq("V4-C2")
    )

    registry.loc[mask, "status"] = "COMPLETE"

    registry.loc[
        mask,
        "result"
    ] = (
        "Best epoch 4; val macro AP 0.2773; "
        "macro AUROC 0.7613; micro F1 0.3352; "
        "macro F1 0.2213 at threshold 0.50"
    )

    registry.loc[
        mask,
        "limitation"
    ] = (
        "Validation only; threshold 0.50 preliminary; "
        "pneumothorax, nodule and scarring had zero recall"
    )

    # Mark matched weighted BCE as running
    if not (
        registry["task"]
        .astype(str)
        .eq("V4-C1")
        .any()
    ):

        new = pd.DataFrame([{
            "task": "V4-C1",
            "experiment":
                "DenseNet121 weighted BCE matched control",
            "status": "RUNNING",
            "result": "Terminal 1",
            "limitation":
                "Validation results pending; test not accessed"
        }])

        registry = pd.concat(
            [registry, new],
            ignore_index=True
        )

    registry.to_csv(
        registry_path,
        index=False
    )

print("=" * 80)
print("V4 FOCAL RESULT RECORDED")
print("=" * 80)

for key, value in result.items():
    print(f"{key}: {value}")

print("\nImportant:")
print("Focal validation result is frozen.")
print("Test set was not accessed.")
print("No threshold optimization was performed.")
print("Weighted BCE is recorded as the current matched control.")
print("No model training was started in Terminal 2.")

print("\nTASK COMPLETE")
