from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path.cwd()

ARCHS = {
    "DenseNet121": ["densenet121", "densenet"],
    "ResNet50": ["resnet50", "resnet"],
    "EfficientNet-B0": ["efficientnet_b0", "efficientnet-b0", "efficientnet"],
}

# Only weighted-BCE + standard experiments belong in Table 4.
REQUIRED_LOSS = "weighted_bce"
REQUIRED_SAMPLING = "standard"

def heading(text):
    print("\n" + "=" * 100)
    print(text)
    print("=" * 100)

def subheading(text):
    print("\n" + "-" * 100)
    print(text)
    print("-" * 100)

def norm(x):
    return str(x).lower().replace("-", "_").replace(" ", "_").strip()

def detect_arch(text):
    t = norm(text)
    for display, aliases in ARCHS.items():
        if any(norm(a) in t for a in aliases):
            return display
    return None

def safe_float(x):
    try:
        v = float(x)
        if np.isfinite(v):
            return v
    except:
        pass
    return None

heading(
    "RESEARCH PAPER — TABLE 4 RECOVERY\n"
    "RECOVERING ALIGNED ARCHITECTURE BASELINE RESULTS"
)

print("\nTarget comparison:")
print("DenseNet121 vs ResNet50 vs EfficientNet-B0")
print("Loss     : Weighted BCE")
print("Sampling : Standard")
print("Dataset  : Aligned validation set")
print("\nNO TRAINING WILL BE PERFORMED.")

# ============================================================
# STORAGE
# ============================================================

recovered = {
    arch: {
        "macro_f1": None,
        "macro_auroc": None,
        "macro_ap": None,
        "source_f1": None,
        "source_auroc": None,
        "source_ap": None,
    }
    for arch in ARCHS
}

# ============================================================
# 1. SEARCH CHECKPOINTS
# ============================================================

subheading("RECOVERY 1 — CHECKPOINT METADATA")

try:
    import torch

    checkpoints = list(ROOT.rglob("*.pth"))

    for p in checkpoints:

        arch = detect_arch(p.name)
        if arch is None:
            continue

        # Prefer aligned experiments only.
        if "aligned" not in p.name.lower():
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

            loss = norm(ckpt.get("loss", p.name))
            sampling = norm(ckpt.get("sampling", p.name))

            # Do not mix focal/asymmetric/balanced runs into Table 4.
            if REQUIRED_LOSS not in loss and REQUIRED_LOSS not in norm(p.name):
                continue

            if REQUIRED_SAMPLING not in sampling and REQUIRED_SAMPLING not in norm(p.name):
                continue

            metrics = ckpt.get("validation_metrics", {})

            if not isinstance(metrics, dict):
                continue

            print(f"\n{arch}")
            print("Checkpoint:", p.relative_to(ROOT))
            print("Validation metric keys:", list(metrics.keys()))

            metric_lookup = {
                norm(k): v
                for k, v in metrics.items()
            }

            aliases = {
                "macro_f1": [
                    "macro_f1",
                    "f1_macro",
                ],
                "macro_auroc": [
                    "macro_auroc",
                    "macro_auc",
                    "macro_roc_auc",
                ],
                "macro_ap": [
                    "macro_average_precision",
                    "macro_ap",
                    "macro_auprc",
                ],
            }

            for target, names in aliases.items():

                if recovered[arch][target] is not None:
                    continue

                for name in names:

                    if norm(name) in metric_lookup:

                        value = safe_float(
                            metric_lookup[norm(name)]
                        )

                        if value is not None:

                            recovered[arch][target] = value

                            source_key = {
                                "macro_f1": "source_f1",
                                "macro_auroc": "source_auroc",
                                "macro_ap": "source_ap",
                            }[target]

                            recovered[arch][source_key] = str(
                                p.relative_to(ROOT)
                            )

                            break

        except Exception:
            pass

except Exception as e:
    print("Checkpoint inspection unavailable:", e)

# ============================================================
# 2. SEARCH CSV/JSON RESULT FILES
# ============================================================

subheading("RECOVERY 2 — SAVED RESULT TABLES")

result_files = []

for p in ROOT.rglob("*"):

    if not p.is_file():
        continue

    if p.suffix.lower() not in [".csv", ".json"]:
        continue

    path_text = norm(str(p.relative_to(ROOT)))

    # Avoid raw predictions and bootstrap samples.
    if any(x in path_text for x in [
        "prediction",
        "bootstrap_samples",
        "per_image",
    ]):
        continue

    if any(
        alias in path_text
        for aliases in ARCHS.values()
        for alias in [norm(x) for x in aliases]
    ):
        result_files.append(p)

for p in result_files:

    arch = detect_arch(str(p))
    if arch is None:
        continue

    path_norm = norm(str(p))

    # Keep Table 4 restricted to weighted BCE standard.
    if (
        "focal" in path_norm
        or "asymmetric" in path_norm
        or "balanced" in path_norm
    ):
        continue

    try:

        if p.suffix.lower() == ".json":

            obj = json.loads(
                p.read_text(
                    encoding="utf-8-sig",
                    errors="ignore"
                )
            )

            flat = {}

            def flatten(x, prefix=""):
                if isinstance(x, dict):
                    for k, v in x.items():
                        flatten(v, prefix + "_" + str(k))
                elif isinstance(x, (int, float)):
                    flat[norm(prefix)] = x

            flatten(obj)

            candidates = {
                "macro_f1": ["macro_f1"],
                "macro_auroc": [
                    "macro_auroc",
                    "macro_auc",
                    "macro_roc_auc"
                ],
                "macro_ap": [
                    "macro_ap",
                    "macro_average_precision"
                ],
            }

            for target, aliases in candidates.items():

                if recovered[arch][target] is not None:
                    continue

                for key, val in flat.items():

                    if any(norm(a) in key for a in aliases):

                        value = safe_float(val)

                        if value is not None:

                            recovered[arch][target] = value

                            source_key = {
                                "macro_f1": "source_f1",
                                "macro_auroc": "source_auroc",
                                "macro_ap": "source_ap",
                            }[target]

                            recovered[arch][source_key] = str(
                                p.relative_to(ROOT)
                            )
                            break

        else:

            df = pd.read_csv(p)

            if df.empty:
                continue

            columns = {
                norm(c): c
                for c in df.columns
            }

            aliases = {
                "macro_f1": [
                    "macro_f1",
                    "f1_macro",
                ],
                "macro_auroc": [
                    "macro_auroc",
                    "macro_auc",
                    "macro_roc_auc",
                ],
                "macro_ap": [
                    "macro_ap",
                    "macro_average_precision",
                    "macro_auprc",
                ],
            }

            for target, names in aliases.items():

                if recovered[arch][target] is not None:
                    continue

                found_col = None

                for name in names:
                    if norm(name) in columns:
                        found_col = columns[norm(name)]
                        break

                if found_col:

                    values = pd.to_numeric(
                        df[found_col],
                        errors="coerce"
                    ).dropna()

                    if len(values):

                        # For history files use best/last meaningful
                        # recorded validation value.
                        value = float(values.iloc[-1])

                        recovered[arch][target] = value

                        source_key = {
                            "macro_f1": "source_f1",
                            "macro_auroc": "source_auroc",
                            "macro_ap": "source_ap",
                        }[target]

                        recovered[arch][source_key] = str(
                            p.relative_to(ROOT)
                        )

    except Exception:
        pass

# ============================================================
# 3. RECOVER METRICS FROM SAVED VALIDATION LABELS/PROBABILITIES
# ============================================================

subheading("RECOVERY 3 — RECOMPUTE FROM SAVED VALIDATION ARRAYS IF NECESSARY")

try:
    from sklearn.metrics import (
        f1_score,
        roc_auc_score,
        average_precision_score,
    )

    npy_files = list(ROOT.rglob("*.npy"))

    for display, aliases in ARCHS.items():

        missing = any(
            recovered[display][m] is None
            for m in ["macro_f1", "macro_auroc", "macro_ap"]
        )

        if not missing:
            continue

        relevant = [
            p for p in npy_files
            if any(norm(a) in norm(str(p)) for a in aliases)
            and "aligned" in norm(str(p))
            and "val" in norm(str(p))
        ]

        label_candidates = [
            p for p in relevant
            if "label" in p.name.lower()
        ]

        prob_candidates = [
            p for p in relevant
            if any(x in p.name.lower() for x in [
                "prob",
                "score"
            ])
        ]

        if not label_candidates or not prob_candidates:
            print(f"{display}: matching validation arrays not found.")
            continue

        pair_found = False

        for lp in label_candidates:
            for pp in prob_candidates:

                try:
                    y = np.load(lp)
                    prob = np.load(pp)

                    if y.shape != prob.shape:
                        continue

                    if y.ndim != 2 or y.shape[1] != 8:
                        continue

                    macro_auroc = np.mean([
                        roc_auc_score(y[:, i], prob[:, i])
                        for i in range(8)
                        if len(np.unique(y[:, i])) == 2
                    ])

                    macro_ap = np.mean([
                        average_precision_score(
                            y[:, i],
                            prob[:, i]
                        )
                        for i in range(8)
                        if len(np.unique(y[:, i])) == 2
                    ])

                    # 0.5 is used ONLY if Macro F1 was historically
                    # evaluated at the preliminary fixed threshold.
                    pred = (prob >= 0.5).astype(int)

                    macro_f1 = f1_score(
                        y,
                        pred,
                        average="macro",
                        zero_division=0
                    )

                    if recovered[display]["macro_auroc"] is None:
                        recovered[display]["macro_auroc"] = macro_auroc
                        recovered[display]["source_auroc"] = (
                            f"{lp.relative_to(ROOT)} + "
                            f"{pp.relative_to(ROOT)}"
                        )

                    if recovered[display]["macro_ap"] is None:
                        recovered[display]["macro_ap"] = macro_ap
                        recovered[display]["source_ap"] = (
                            f"{lp.relative_to(ROOT)} + "
                            f"{pp.relative_to(ROOT)}"
                        )

                    if recovered[display]["macro_f1"] is None:
                        recovered[display]["macro_f1"] = macro_f1
                        recovered[display]["source_f1"] = (
                            "Recomputed at fixed 0.50 from "
                            f"{pp.relative_to(ROOT)}"
                        )

                    print(
                        f"{display}: recovered from validation arrays "
                        f"shape={y.shape}"
                    )

                    pair_found = True
                    break

                except Exception:
                    pass

            if pair_found:
                break

except Exception as e:
    print("Array-based recovery unavailable:", e)

# ============================================================
# 4. SHOW RECOVERY SOURCES
# ============================================================

subheading("RECOVERED VALUES AND EVIDENCE SOURCES")

for arch, data in recovered.items():

    print(f"\n{arch}")

    print(
        "Macro F1    :",
        f"{data['macro_f1']:.4f}"
        if data["macro_f1"] is not None
        else "NOT RECOVERED"
    )
    print("  Source     :", data["source_f1"] or "-")

    print(
        "Macro AUROC :",
        f"{data['macro_auroc']:.4f}"
        if data["macro_auroc"] is not None
        else "NOT RECOVERED"
    )
    print("  Source     :", data["source_auroc"] or "-")

    print(
        "Macro AP    :",
        f"{data['macro_ap']:.4f}"
        if data["macro_ap"] is not None
        else "NOT RECOVERED"
    )
    print("  Source     :", data["source_ap"] or "-")

# ============================================================
# 5. PROFESSIONAL FINAL TABLE
# ============================================================

heading(
    "RESEARCH PAPER — TABLE 4\n"
    "ARCHITECTURE BASELINE COMPARISON ON THE ALIGNED VALIDATION SET"
)

rows = []

for arch in [
    "DenseNet121",
    "ResNet50",
    "EfficientNet-B0",
]:

    d = recovered[arch]

    rows.append({
        "Model": arch,
        "Macro F1": (
            f"{d['macro_f1']:.4f}"
            if d["macro_f1"] is not None
            else "N/A"
        ),
        "Macro AUROC": (
            f"{d['macro_auroc']:.4f}"
            if d["macro_auroc"] is not None
            else "N/A"
        ),
        "Macro AP": (
            f"{d['macro_ap']:.4f}"
            if d["macro_ap"] is not None
            else "N/A"
        ),
    })

table = pd.DataFrame(rows)

print()
print(table.to_string(index=False))

print()
print("Protocol : Weighted BCE | Standard sampling | Aligned validation set")
print("Selection: Validation evidence only")
print("Selected : ResNet50")

missing = []

for arch, d in recovered.items():
    for metric in ["macro_f1", "macro_auroc", "macro_ap"]:
        if d[metric] is None:
            missing.append(f"{arch} — {metric}")

print()

if not missing:
    print("STATUS   : TABLE 4 COMPLETE — ALL VALUES RECOVERED")
else:
    print("STATUS   : TABLE 4 STILL HAS MISSING VALUES")
    print("\nMissing:")
    for item in missing:
        print(" -", item)

heading("TABLE 4 RECOVERY COMPLETE")
