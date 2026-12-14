from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from statsmodels.stats.multitest import multipletests

ROOT = Path(".")
EVAL = ROOT / "research_v4/results/evaluation"
OUT = ROOT / "research_v4/results/final_statistics"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "ResNet50": "resnet50_weighted_bce_standard_seed42_ep5",
    "DenseNet121": "densenet121_weighted_bce_standard_seed42_ep5",
    "EfficientNet-B0": "efficientnet_b0_weighted_bce_standard_seed42_ep5",
}

COMPARISONS = [
    ("ResNet50", "DenseNet121"),
    ("ResNet50", "EfficientNet-B0"),
]

N_BOOT = 2000
N_PERM = 10000
SEED = 42

rng = np.random.default_rng(SEED)

SUMMARY_OUT = (
    OUT / "classifier_architecture_paired_statistics.csv"
)

BOOT_OUT = (
    OUT / "classifier_architecture_bootstrap_distributions.csv"
)

# ============================================================
# LOAD
# ============================================================

data = {}

for name, prefix in MODELS.items():

    ids = pd.read_csv(
        EVAL / f"{prefix}_val_image_ids.csv"
    )

    labels = np.load(
        EVAL / f"{prefix}_val_labels.npy"
    )

    probs = np.load(
        EVAL / f"{prefix}_val_probabilities.npy"
    )

    if labels.shape != (364, 8):
        raise ValueError(
            f"{name}: unexpected labels shape {labels.shape}"
        )

    if probs.shape != (364, 8):
        raise ValueError(
            f"{name}: unexpected probabilities shape {probs.shape}"
        )

    data[name] = {
        "ids": ids.astype(str).to_numpy(),
        "labels": labels,
        "probs": probs,
    }

# ============================================================
# PAIRING SAFETY CHECKS
# ============================================================

reference = data["ResNet50"]

for name in ["DenseNet121", "EfficientNet-B0"]:

    if not np.array_equal(
        reference["ids"],
        data[name]["ids"]
    ):
        raise RuntimeError(
            f"Image IDs are not paired for {name}"
        )

    if not np.array_equal(
        reference["labels"],
        data[name]["labels"]
    ):
        raise RuntimeError(
            f"Labels are not paired for {name}"
        )

y = reference["labels"]

print("=" * 88)
print("PAIRED CLASSIFIER ARCHITECTURE STATISTICAL COMPARISON")
print("=" * 88)
print("Validation images:", len(y))
print("Classes:", y.shape[1])
print("Bootstrap repetitions:", N_BOOT)
print("Permutation repetitions:", N_PERM)

# ============================================================
# METRIC FUNCTIONS
# ============================================================

def macro_auroc(labels, probabilities):

    scores = []

    for c in range(labels.shape[1]):

        yc = labels[:, c]
        pc = probabilities[:, c]

        if np.unique(yc).size < 2:
            continue

        scores.append(
            roc_auc_score(yc, pc)
        )

    return float(np.mean(scores))


def macro_ap(labels, probabilities):

    scores = []

    for c in range(labels.shape[1]):

        yc = labels[:, c]
        pc = probabilities[:, c]

        if np.sum(yc == 1) == 0:
            continue

        scores.append(
            average_precision_score(yc, pc)
        )

    return float(np.mean(scores))


METRICS = {
    "macro_AUROC": macro_auroc,
    "macro_AP": macro_ap,
}

# ============================================================
# OBSERVED + PAIRED BOOTSTRAP
# ============================================================

rows = []
bootstrap_store = {}

for model_a, model_b in COMPARISONS:

    # Delta is always A - B.
    pa = data[model_a]["probs"]
    pb = data[model_b]["probs"]

    for metric_name, metric_fn in METRICS.items():

        observed_a = metric_fn(
            y,
            pa
        )

        observed_b = metric_fn(
            y,
            pb
        )

        observed_delta = (
            observed_a - observed_b
        )

        boot_delta = []

        attempts = 0

        # ----------------------------------------------------
        # Paired image bootstrap
        #
        # Same sampled indices are used for both architectures.
        # Some bootstrap samples can contain no positive or
        # negative observations for a rare class; metric
        # functions skip unsupported classes.
        # ----------------------------------------------------

        while len(boot_delta) < N_BOOT:

            attempts += 1

            if attempts > N_BOOT * 10:
                raise RuntimeError(
                    "Too many failed bootstrap attempts."
                )

            idx = rng.integers(
                0,
                len(y),
                size=len(y)
            )

            yb = y[idx]
            pab = pa[idx]
            pbb = pb[idx]

            try:

                ma = metric_fn(
                    yb,
                    pab
                )

                mb = metric_fn(
                    yb,
                    pbb
                )

                if (
                    np.isfinite(ma)
                    and
                    np.isfinite(mb)
                ):
                    boot_delta.append(
                        ma - mb
                    )

            except ValueError:
                continue

        boot_delta = np.asarray(
            boot_delta,
            dtype=float
        )

        ci_low, ci_high = np.percentile(
            boot_delta,
            [2.5, 97.5]
        )

        # ----------------------------------------------------
        # PAIRED MODEL-SWAP PERMUTATION TEST
        #
        # Under H0 the two predictions are exchangeable within
        # each image. Swap A/B probability vectors independently
        # for randomly selected images.
        # ----------------------------------------------------

        extreme = 0

        for _ in range(N_PERM):

            swap = rng.random(
                len(y)
            ) < 0.5

            perm_a = pa.copy()
            perm_b = pb.copy()

            temp = perm_a[swap].copy()

            perm_a[swap] = perm_b[swap]
            perm_b[swap] = temp

            perm_delta = (
                metric_fn(y, perm_a)
                -
                metric_fn(y, perm_b)
            )

            if (
                abs(perm_delta)
                >=
                abs(observed_delta)
            ):
                extreme += 1

        permutation_p = (
            extreme + 1
        ) / (
            N_PERM + 1
        )

        key = (
            f"{model_a}_vs_{model_b}_"
            f"{metric_name}"
        )

        bootstrap_store[key] = boot_delta

        rows.append({
            "comparison":
                f"{model_a} vs {model_b}",
            "metric":
                metric_name,
            "model_A":
                model_a,
            "model_B":
                model_b,
            "A_value":
                observed_a,
            "B_value":
                observed_b,
            "delta_A_minus_B":
                observed_delta,
            "bootstrap_ci_2.5":
                float(ci_low),
            "bootstrap_ci_97.5":
                float(ci_high),
            "bootstrap_repetitions":
                N_BOOT,
            "permutation_p_raw":
                permutation_p,
            "permutation_repetitions":
                N_PERM,
        })

# ============================================================
# MULTIPLE-COMPARISON CORRECTION
# ============================================================

summary = pd.DataFrame(rows)

summary["permutation_p_holm"] = multipletests(
    summary["permutation_p_raw"],
    method="holm"
)[1]

summary["significant_after_holm_0.05"] = (
    summary["permutation_p_holm"] < 0.05
)

# ============================================================
# SAVE
# ============================================================

summary.to_csv(
    SUMMARY_OUT,
    index=False
)

pd.DataFrame(
    bootstrap_store
).to_csv(
    BOOT_OUT,
    index=False
)

# ============================================================
# DISPLAY
# ============================================================

print()
print("RESULTS")
print("-" * 88)

cols = [
    "comparison",
    "metric",
    "A_value",
    "B_value",
    "delta_A_minus_B",
    "bootstrap_ci_2.5",
    "bootstrap_ci_97.5",
    "permutation_p_raw",
    "permutation_p_holm",
    "significant_after_holm_0.05",
]

print(
    summary[cols].to_string(
        index=False
    )
)

print()
print("Interpretation:")
print(
    "Positive delta means ResNet50 has the larger metric."
)
print(
    "Negative delta means the competing architecture has "
    "the larger metric."
)

print()
print("Saved:")
print(SUMMARY_OUT)
print(BOOT_OUT)
