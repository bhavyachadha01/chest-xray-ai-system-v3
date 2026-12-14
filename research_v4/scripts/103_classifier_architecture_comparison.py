from pathlib import Path
import pandas as pd
import json
import re

ROOT = Path.cwd()

def title(text):
    print("\n" + "=" * 110)
    print(text)
    print("=" * 110)

def subtitle(text):
    print("\n" + "-" * 110)
    print(text)
    print("-" * 110)

title(
    "RESEARCH PAPER EVIDENCE — TABLE 4\n"
    "CLASSIFIER ARCHITECTURE BASELINE COMPARISON"
)

print("\nPurpose:")
print(
    "Compare DenseNet121, ResNet50 and EfficientNet-B0 under the aligned "
    "validation protocol used for classifier model selection."
)

RESULT_DIRS = [
    ROOT / "research_v4" / "results" / "FINAL_RESULTS",
    ROOT / "research_v4" / "results",
]

# --------------------------------------------------------------------------
# TABLE 4A — FIND RELEVANT FILES
# --------------------------------------------------------------------------

subtitle("TABLE 4A — ARCHITECTURE COMPARISON RESULT FILES")

keywords = [
    "compare",
    "comparison",
    "classifier",
    "aligned",
    "validation",
    "experiment",
]

candidate_files = []

for directory in RESULT_DIRS:

    if not directory.exists():
        continue

    for p in directory.rglob("*"):

        if not p.is_file():
            continue

        if p.suffix.lower() not in [".csv", ".json"]:
            continue

        name = p.name.lower()

        # We want classifier experiment/result files,
        # not huge prediction-level files.
        if any(k in name for k in keywords):

            if not any(
                bad in name
                for bad in [
                    "prediction",
                    "sample",
                    "bootstrap_samples",
                    "image_level",
                ]
            ):
                candidate_files.append(p)

candidate_files = sorted(set(candidate_files))

for p in candidate_files:
    print(p.relative_to(ROOT))

if not candidate_files:
    print("NO CANDIDATE RESULT FILES FOUND.")

# --------------------------------------------------------------------------
# HELPER
# --------------------------------------------------------------------------

def normalize(s):
    return str(s).strip().lower().replace("-", "_").replace(" ", "_")

metric_aliases = {
    "micro_f1": [
        "micro_f1",
        "microf1",
        "f1_micro",
    ],
    "macro_f1": [
        "macro_f1",
        "macrof1",
        "f1_macro",
    ],
    "macro_auroc": [
        "macro_auroc",
        "macro_auc",
        "macro_roc_auc",
        "roc_auc_macro",
    ],
    "macro_ap": [
        "macro_ap",
        "macro_average_precision",
        "average_precision_macro",
        "macro_auprc",
        "macro_pr_auc",
    ],
    "macro_brier": [
        "macro_brier",
        "brier",
        "mean_brier",
        "brier_score",
    ],
}

def find_col(columns, aliases):
    mapping = {
        normalize(c): c
        for c in columns
    }

    for alias in aliases:
        if normalize(alias) in mapping:
            return mapping[normalize(alias)]

    return None

# --------------------------------------------------------------------------
# TABLE 4B — PRINT EXISTING COMPARISON TABLES
# --------------------------------------------------------------------------

subtitle("TABLE 4B — EXISTING MODEL COMPARISON TABLES")

comparison_files = []

for p in candidate_files:

    n = p.name.lower()

    if (
        "compare" in n
        or "comparison" in n
        or "experiment" in n
    ):
        comparison_files.append(p)

if comparison_files:

    for p in comparison_files:

        print("\nFILE:", p.relative_to(ROOT))

        try:

            if p.suffix.lower() == ".csv":

                df = pd.read_csv(p)

                print("Shape:", df.shape)

                if len(df) <= 100:
                    print(df.to_string(index=False))
                else:
                    print(df.head(30).to_string(index=False))

            else:

                obj = json.loads(
                    p.read_text(
                        encoding="utf-8-sig"
                    )
                )

                print(
                    json.dumps(
                        obj,
                        indent=2
                    )
                )

        except Exception as e:

            print("ERROR:", e)

else:
    print("No explicit comparison table found.")

# --------------------------------------------------------------------------
# TABLE 4C — SEARCH FOR ALIGNED EXPERIMENT SUMMARY FILES
# --------------------------------------------------------------------------

subtitle("TABLE 4C — ALIGNED CLASSIFIER EXPERIMENT SUMMARIES")

experiment_rows = []

ARCHITECTURES = [
    "densenet121",
    "resnet50",
    "efficientnet_b0",
]

for directory in RESULT_DIRS:

    if not directory.exists():
        continue

    for p in directory.rglob("*.csv"):

        name = p.name.lower()

        if not any(
            arch in name
            for arch in ARCHITECTURES
        ):
            continue

        if any(
            bad in name
            for bad in [
                "prediction",
                "bootstrap_samples",
                "per_image",
            ]
        ):
            continue

        try:
            df = pd.read_csv(p)
        except Exception:
            continue

        if df.empty:
            continue

        # Detect architecture from filename
        architecture = None

        for arch in ARCHITECTURES:
            if arch in name:
                architecture = arch
                break

        if architecture is None:
            continue

        # Detect loss
        loss = "unknown"

        for x in [
            "weighted_bce",
            "asymmetric",
            "focal",
            "bce",
        ]:
            if x in name:
                loss = x
                break

        # Detect sampling
        sampling = "unknown"

        if "balanced" in name:
            sampling = "balanced"
        elif "standard" in name:
            sampling = "standard"

        # Try aggregate metric columns
        row = {
            "Architecture": architecture,
            "Loss": loss,
            "Sampling": sampling,
            "Source": str(p.relative_to(ROOT)),
        }

        found_metric = False

        for metric, aliases in metric_aliases.items():

            col = find_col(
                df.columns,
                aliases
            )

            if col is not None:

                values = pd.to_numeric(
                    df[col],
                    errors="coerce"
                ).dropna()

                if len(values):

                    row[metric] = float(
                        values.iloc[-1]
                    )

                    found_metric = True

        # Some files store metrics vertically:
        # metric,value
        if not found_metric and len(df.columns) >= 2:

            first = df.columns[0]
            second = df.columns[1]

            try:

                metric_map = {
                    normalize(k): v
                    for k, v in zip(
                        df[first],
                        df[second]
                    )
                }

                for metric, aliases in metric_aliases.items():

                    for alias in aliases:

                        key = normalize(alias)

                        if key in metric_map:

                            try:
                                row[metric] = float(
                                    metric_map[key]
                                )
                                found_metric = True
                            except Exception:
                                pass

            except Exception:
                pass

        if found_metric:
            experiment_rows.append(row)

if experiment_rows:

    experiment_df = pd.DataFrame(
        experiment_rows
    )

    experiment_df = experiment_df.drop_duplicates()

    print(
        experiment_df.to_string(
            index=False
        )
    )

else:

    print(
        "No architecture-level metric rows could be "
        "automatically reconstructed from individual files."
    )

# --------------------------------------------------------------------------
# TABLE 4D — CHECKPOINT INVENTORY
# --------------------------------------------------------------------------

subtitle("TABLE 4D — TRAINED ARCHITECTURE CHECKPOINT INVENTORY")

model_dir = ROOT / "models" / "research_v4"

checkpoint_rows = []

if model_dir.exists():

    for p in model_dir.rglob("*.pth"):

        name = p.name.lower()

        architecture = None

        for arch in ARCHITECTURES:

            if arch in name:
                architecture = arch
                break

        if architecture is None:
            continue

        checkpoint_rows.append({
            "Architecture": architecture,
            "Checkpoint": p.name,
            "Size_MB": round(
                p.stat().st_size / (1024 * 1024),
                2
            ),
        })

if checkpoint_rows:

    checkpoints = pd.DataFrame(
        checkpoint_rows
    ).sort_values(
        ["Architecture", "Checkpoint"]
    )

    print(
        checkpoints.to_string(
            index=False
        )
    )

else:
    print("No architecture checkpoints found.")

# --------------------------------------------------------------------------
# TABLE 4E — CHECKPOINT METADATA
# --------------------------------------------------------------------------

subtitle("TABLE 4E — CHECKPOINT VALIDATION METADATA")

try:
    import torch

    metadata_rows = []

    if model_dir.exists():

        for p in model_dir.rglob("*.pth"):

            name = p.name.lower()

            architecture = None

            for arch in ARCHITECTURES:
                if arch in name:
                    architecture = arch
                    break

            if architecture is None:
                continue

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

                if not isinstance(
                    ckpt,
                    dict
                ):
                    continue

                row = {
                    "Architecture": ckpt.get(
                        "architecture",
                        architecture
                    ),
                    "Loss": ckpt.get(
                        "loss",
                        "N/A"
                    ),
                    "Sampling": ckpt.get(
                        "sampling",
                        "N/A"
                    ),
                    "Epoch": ckpt.get(
                        "epoch",
                        "N/A"
                    ),
                    "Checkpoint": p.name,
                }

                vm = ckpt.get(
                    "validation_metrics",
                    {}
                )

                if isinstance(vm, dict):

                    row["Val_Micro_F1"] = vm.get(
                        "micro_f1",
                        vm.get(
                            "micro_F1",
                            "N/A"
                        )
                    )

                    row["Val_Macro_F1"] = vm.get(
                        "macro_f1",
                        vm.get(
                            "macro_F1",
                            "N/A"
                        )
                    )

                    row["Val_Macro_AUROC"] = vm.get(
                        "macro_auroc",
                        vm.get(
                            "macro_auc",
                            "N/A"
                        )
                    )

                    row["Val_Macro_AP"] = vm.get(
                        "macro_average_precision",
                        vm.get(
                            "macro_ap",
                            "N/A"
                        )
                    )

                    row["Val_Macro_Brier"] = vm.get(
                        "macro_brier",
                        vm.get(
                            "brier",
                            "N/A"
                        )
                    )

                row["Selection_metric"] = ckpt.get(
                    "selection_metric",
                    "N/A"
                )

                metadata_rows.append(row)

            except Exception as e:

                metadata_rows.append({
                    "Architecture": architecture,
                    "Checkpoint": p.name,
                    "Load_error": str(e)[:100],
                })

    if metadata_rows:

        metadata_df = pd.DataFrame(
            metadata_rows
        )

        print(
            metadata_df.to_string(
                index=False
            )
        )

    else:
        print(
            "No checkpoint validation metadata recovered."
        )

except Exception as e:

    print(
        "PyTorch checkpoint inspection unavailable:",
        e
    )

# --------------------------------------------------------------------------
# TABLE 4F — FINAL ALIGNED ARCHITECTURE COMPARISON
# --------------------------------------------------------------------------

subtitle("TABLE 4F — FINAL ALIGNED ARCHITECTURE COMPARISON")

print(
    "Use ONLY experiments trained/evaluated on the same aligned "
    "train/validation protocol for the paper comparison."
)

print()
print(
    "Required architecture rows:"
)
print("1. DenseNet121")
print("2. ResNet50")
print("3. EfficientNet-B0")

print()
print(
    "Required comparison metrics:"
)
print("- Micro F1")
print("- Macro F1")
print("- Macro AUROC")
print("- Macro Average Precision")
print("- Macro Brier score, if available")

# --------------------------------------------------------------------------
# TABLE 4G — SELECTION REQUIREMENT
# --------------------------------------------------------------------------

subtitle("TABLE 4G — MODEL-SELECTION REQUIREMENT")

print(
    "FINAL MODEL SELECTION MUST BE BASED ON VALIDATION RESULTS."
)

print(
    "Final selected architecture currently recorded: ResNet50"
)

print(
    "Final selected experiment: "
    "aligned_resnet50_weighted_bce_standard_seed42_ep5"
)

print(
    "Final test and NIH external results must NOT be used "
    "to choose between architectures."
)

title(
    "TABLE 4 EXTRACTION COMPLETE\n"
    "CLASSIFIER ARCHITECTURE BASELINE COMPARISON"
)
