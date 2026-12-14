from pathlib import Path
import pandas as pd
import numpy as np
import torch

ROOT = Path.cwd()

MODELS = {
    "DenseNet121": "densenet121",
    "ResNet50": "resnet50",
    "EfficientNet-B0": "efficientnet_b0",
}

METRIC_ALIASES = {
    "Macro F1": ["macro_f1", "macro f1", "f1_macro"],
    "Macro AUROC": ["macro_auroc", "macro_auc", "macro_roc_auc"],
    "Macro AP": ["macro_average_precision", "macro_ap", "macro_auprc"],
}

def clean(x):
    return str(x).lower().replace("-", "_").replace(" ", "_").strip()

def heading(text):
    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)

def valid_file(path, arch):
    s = clean(str(path))

    if arch not in s:
        return False

    # Must be aligned weighted-BCE standard experiment
    if "aligned" not in s:
        return False

    if "weighted_bce" not in s:
        return False

    if "standard" not in s:
        return False

    # Absolutely exclude invalid populations/protocols
    banned = [
        "final_test",
        "_test_",
        "nih",
        "external",
        "oof",
        "bootstrap",
        "pre_strict",
    ]

    if any(x in s for x in banned):
        return False

    return True


def extract_metrics_dict(d):
    result = {}

    if not isinstance(d, dict):
        return result

    normalized = {clean(k): v for k, v in d.items()}

    for display, aliases in METRIC_ALIASES.items():

        for alias in aliases:

            key = clean(alias)

            if key in normalized:

                try:
                    value = float(normalized[key])

                    if np.isfinite(value):
                        result[display] = value
                        break

                except:
                    pass

    return result


heading(
    "RESEARCH PAPER — TABLE 4\n"
    "MATCHED CLASSIFIER ARCHITECTURE COMPARISON"
)

print("""
STRICT PROTOCOL
---------------
Population : Aligned validation set
Loss       : Weighted BCE
Sampling   : Standard
Seed       : 42
Epochs     : 5
Test data  : EXCLUDED
NIH data   : EXCLUDED
OOF models : EXCLUDED
""")

results = {}

# ============================================================
# RECOVER EACH MODEL
# ============================================================

for display, arch in MODELS.items():

    recovered = {
        "Macro F1": None,
        "Macro AUROC": None,
        "Macro AP": None,
    }

    sources = {}

    # --------------------------------------------------------
    # A. CHECKPOINT METADATA
    # --------------------------------------------------------

    for p in ROOT.rglob("*.pth"):

        if not valid_file(p, arch):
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

            if not isinstance(ckpt, dict):
                continue

            metrics = ckpt.get("validation_metrics", {})

            found = extract_metrics_dict(metrics)

            for metric, value in found.items():

                if recovered[metric] is None:

                    recovered[metric] = value
                    sources[metric] = str(
                        p.relative_to(ROOT)
                    )

        except:
            pass

    # --------------------------------------------------------
    # B. VALIDATION CSV FILES
    # --------------------------------------------------------

    for p in ROOT.rglob("*.csv"):

        if not valid_file(p, arch):
            continue

        name = clean(p.name)

        # Additional protection
        if "test" in name:
            continue

        try:
            df = pd.read_csv(p)
        except:
            continue

        if df.empty:
            continue

        columns = {
            clean(c): c
            for c in df.columns
        }

        # Horizontal metric format
        for metric, aliases in METRIC_ALIASES.items():

            if recovered[metric] is not None:
                continue

            for alias in aliases:

                key = clean(alias)

                if key not in columns:
                    continue

                vals = pd.to_numeric(
                    df[columns[key]],
                    errors="coerce"
                ).dropna()

                if len(vals):

                    recovered[metric] = float(
                        vals.iloc[-1]
                    )

                    sources[metric] = str(
                        p.relative_to(ROOT)
                    )

                    break

        # Vertical metric/value format
        if len(df.columns) >= 2:

            for _, row in df.iterrows():

                metric_name = clean(row.iloc[0])

                for metric, aliases in METRIC_ALIASES.items():

                    if recovered[metric] is not None:
                        continue

                    if metric_name not in [
                        clean(a) for a in aliases
                    ]:
                        continue

                    try:
                        value = float(row.iloc[1])

                        if np.isfinite(value):

                            recovered[metric] = value

                            sources[metric] = str(
                                p.relative_to(ROOT)
                            )

                    except:
                        pass

    # --------------------------------------------------------
    # C. VALIDATION ARRAYS
    # --------------------------------------------------------

    missing = [
        metric
        for metric, value in recovered.items()
        if value is None
    ]

    if missing:

        try:
            from sklearn.metrics import (
                f1_score,
                roc_auc_score,
                average_precision_score,
            )

            npys = [
                p for p in ROOT.rglob("*.npy")
                if valid_file(p, arch)
                and "val" in clean(p.name)
            ]

            label_files = [
                p for p in npys
                if "label" in clean(p.name)
            ]

            probability_files = [
                p for p in npys
                if (
                    "prob" in clean(p.name)
                    or "score" in clean(p.name)
                )
            ]

            pair = None

            for lp in label_files:

                for pp in probability_files:

                    try:
                        y = np.load(lp)
                        prob = np.load(pp)

                        if (
                            y.shape == prob.shape
                            and y.ndim == 2
                            and y.shape[1] == 8
                        ):
                            pair = (lp, pp, y, prob)
                            break

                    except:
                        pass

                if pair:
                    break

            if pair:

                lp, pp, y, prob = pair

                if recovered["Macro AUROC"] is None:

                    aucs = []

                    for i in range(8):

                        if len(np.unique(y[:, i])) == 2:

                            aucs.append(
                                roc_auc_score(
                                    y[:, i],
                                    prob[:, i]
                                )
                            )

                    recovered["Macro AUROC"] = float(
                        np.mean(aucs)
                    )

                    sources["Macro AUROC"] = (
                        f"{lp.relative_to(ROOT)} + "
                        f"{pp.relative_to(ROOT)}"
                    )

                if recovered["Macro AP"] is None:

                    aps = []

                    for i in range(8):

                        if len(np.unique(y[:, i])) == 2:

                            aps.append(
                                average_precision_score(
                                    y[:, i],
                                    prob[:, i]
                                )
                            )

                    recovered["Macro AP"] = float(
                        np.mean(aps)
                    )

                    sources["Macro AP"] = (
                        f"{lp.relative_to(ROOT)} + "
                        f"{pp.relative_to(ROOT)}"
                    )

                if recovered["Macro F1"] is None:

                    pred = (
                        prob >= 0.50
                    ).astype(int)

                    recovered["Macro F1"] = float(
                        f1_score(
                            y,
                            pred,
                            average="macro",
                            zero_division=0
                        )
                    )

                    sources["Macro F1"] = (
                        "Recomputed on validation at "
                        "fixed threshold 0.50 from "
                        f"{pp.relative_to(ROOT)}"
                    )

        except Exception:
            pass

    results[display] = {
        "metrics": recovered,
        "sources": sources,
    }


# ============================================================
# SHOW EXACT EVIDENCE
# ============================================================

print("-" * 88)
print("VALIDATION EVIDENCE")
print("-" * 88)

for model, info in results.items():

    print(f"\n{model}")

    for metric in [
        "Macro F1",
        "Macro AUROC",
        "Macro AP",
    ]:

        value = info["metrics"][metric]

        if value is None:
            print(f"{metric:12s}: NOT FOUND")
        else:
            print(
                f"{metric:12s}: {value:.4f}"
            )
            print(
                f"{'Source':12s}: "
                f"{info['sources'].get(metric, '-')}"
            )


# ============================================================
# PROFESSIONAL PAPER TABLE
# ============================================================

heading(
    "TABLE 4 — ARCHITECTURE BASELINE COMPARISON\n"
    "ALIGNED VALIDATION SET"
)

rows = []

for model in [
    "DenseNet121",
    "ResNet50",
    "EfficientNet-B0",
]:

    metrics = results[model]["metrics"]

    rows.append({
        "Architecture": model,

        "Macro F1": (
            f"{metrics['Macro F1']:.4f}"
            if metrics["Macro F1"] is not None
            else "—"
        ),

        "Macro AUROC": (
            f"{metrics['Macro AUROC']:.4f}"
            if metrics["Macro AUROC"] is not None
            else "—"
        ),

        "Macro AP": (
            f"{metrics['Macro AP']:.4f}"
            if metrics["Macro AP"] is not None
            else "—"
        ),
    })

table = pd.DataFrame(rows)

print()
print(table.to_string(index=False))

print()
print(
    "Protocol: Weighted BCE | Standard sampling | "
    "Seed 42 | 5 epochs"
)

print(
    "Population: Aligned validation set"
)

print(
    "Test/external results used: NO"
)


# ============================================================
# VALIDATE TABLE
# ============================================================

missing = []

for model, info in results.items():

    for metric, value in info["metrics"].items():

        if value is None:

            missing.append(
                f"{model}: {metric}"
            )

print()

if missing:

    print("STATUS: INCOMPLETE — NO VALUES WERE FABRICATED")

    print("\nMissing:")

    for item in missing:
        print(" -", item)

else:

    print("STATUS: COMPLETE — MATCHED VALIDATION RESULTS ONLY")

heading("TABLE 4 FIX COMPLETE")
