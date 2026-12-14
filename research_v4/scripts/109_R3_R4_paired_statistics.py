from pathlib import Path
import numpy as np
import pandas as pd

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path(".")
OUT = ROOT / "research_v4/results/final_statistics"
OUT.mkdir(parents=True, exist_ok=True)

R3_FILE = (
    ROOT / "research_v4/results/caption/"
    "densenet_transformer_seed42_ep5_val_predictions.csv"
)

R4_FILE = (
    ROOT / "research_v4/results/caption/"
    "densenet_guided_transformer_seed42_ep5_val_predictions.csv"
)

SUMMARY_OUT = OUT / "R3_R4_paired_statistical_comparison.csv"
BOOT_OUT = OUT / "R3_R4_paired_bootstrap_distributions.csv"

SEED = 42
N_BOOT = 2000
N_PERM = 10000

METRICS = [
    "bleu1",
    "bleu2",
    "bleu3",
    "bleu4",
    "rouge_l",
]

rng = np.random.default_rng(SEED)

# ============================================================
# LOAD
# ============================================================

r3 = pd.read_csv(R3_FILE)
r4 = pd.read_csv(R4_FILE)

if len(r3) != 732 or len(r4) != 732:
    raise ValueError(
        f"Expected 732 rows; got R3={len(r3)}, R4={len(r4)}"
    )

for column in ["image_id", "report_file", "actual_impression"]:

    a = r3[column].fillna("").astype(str).to_numpy()
    b = r4[column].fillna("").astype(str).to_numpy()

    if not np.array_equal(a, b):
        raise ValueError(
            f"R3/R4 alignment failure: {column}"
        )

if r3["image_id"].duplicated().any():
    raise ValueError("Duplicate R3 image IDs.")

if r4["image_id"].duplicated().any():
    raise ValueError("Duplicate R4 image IDs.")

studies = r3["report_file"].astype(str).to_numpy()
unique_studies = np.unique(studies)

print("=" * 80)
print("R3 vs R4 PAIRED STATISTICAL ANALYSIS")
print("=" * 80)
print("Images:", len(r3))
print("Studies:", len(unique_studies))
print("Bootstrap repetitions:", N_BOOT)
print("Permutation repetitions:", N_PERM)

# Map each study to its image indices.
study_indices = {
    study: np.flatnonzero(studies == study)
    for study in unique_studies
}

results = []
bootstrap_columns = {}

# ============================================================
# ANALYSIS
# ============================================================

for metric in METRICS:

    x = pd.to_numeric(
        r3[metric],
        errors="coerce"
    ).to_numpy(dtype=float)

    y = pd.to_numeric(
        r4[metric],
        errors="coerce"
    ).to_numpy(dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    if not valid.all():
        print(
            f"{metric}: excluding "
            f"{int((~valid).sum())} non-finite pairs."
        )

    x_valid = x[valid]
    y_valid = y[valid]

    delta = y_valid - x_valid

    r3_mean = float(np.mean(x_valid))
    r4_mean = float(np.mean(y_valid))
    mean_delta = float(np.mean(delta))

    # --------------------------------------------------------
    # STUDY-GROUPED PAIRED BOOTSTRAP
    # --------------------------------------------------------

    boot = np.empty(
        N_BOOT,
        dtype=float
    )

    for b in range(N_BOOT):

        sampled_studies = rng.choice(
            unique_studies,
            size=len(unique_studies),
            replace=True
        )

        sampled_indices = np.concatenate([
            study_indices[s]
            for s in sampled_studies
        ])

        xb = x[sampled_indices]
        yb = y[sampled_indices]

        ok = np.isfinite(xb) & np.isfinite(yb)

        boot[b] = np.mean(
            yb[ok] - xb[ok]
        )

    ci_low, ci_high = np.percentile(
        boot,
        [2.5, 97.5]
    )

    bootstrap_columns[metric] = boot

    # --------------------------------------------------------
    # WILCOXON PAIRED TEST
    # --------------------------------------------------------

    if np.allclose(delta, 0):

        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0

    else:

        w = wilcoxon(
            delta,
            zero_method="pratt",
            alternative="two-sided"
        )

        wilcoxon_stat = float(w.statistic)
        wilcoxon_p = float(w.pvalue)

    # --------------------------------------------------------
    # PAIRED SIGN-FLIP PERMUTATION TEST
    # --------------------------------------------------------

    observed = abs(mean_delta)

    extreme = 0

    for _ in range(N_PERM):

        signs = rng.choice(
            np.array([-1.0, 1.0]),
            size=len(delta),
            replace=True
        )

        permuted = abs(
            np.mean(delta * signs)
        )

        if permuted >= observed:
            extreme += 1

    permutation_p = (
        extreme + 1
    ) / (
        N_PERM + 1
    )

    # --------------------------------------------------------
    # PAIRED STANDARDIZED EFFECT SIZE
    # Cohen dz
    # --------------------------------------------------------

    sd_delta = float(
        np.std(
            delta,
            ddof=1
        )
    )

    if sd_delta > 0:
        cohen_dz = mean_delta / sd_delta
    else:
        cohen_dz = 0.0

    # Probability R4 > R3
    r4_better_fraction = float(
        np.mean(delta > 0)
    )

    equal_fraction = float(
        np.mean(delta == 0)
    )

    r3_better_fraction = float(
        np.mean(delta < 0)
    )

    results.append({
        "metric": metric,
        "paired_images": int(valid.sum()),
        "studies": len(unique_studies),
        "R3_mean": r3_mean,
        "R4_mean": r4_mean,
        "delta_R4_minus_R3": mean_delta,
        "bootstrap_ci_2.5": float(ci_low),
        "bootstrap_ci_97.5": float(ci_high),
        "bootstrap_unit": "study",
        "bootstrap_repetitions": N_BOOT,
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_p_raw": wilcoxon_p,
        "permutation_p_raw": permutation_p,
        "permutation_repetitions": N_PERM,
        "cohen_dz": cohen_dz,
        "R4_better_fraction": r4_better_fraction,
        "equal_fraction": equal_fraction,
        "R3_better_fraction": r3_better_fraction,
    })

# ============================================================
# MULTIPLE-COMPARISON CORRECTION
# ============================================================

summary = pd.DataFrame(results)

summary["wilcoxon_p_holm"] = multipletests(
    summary["wilcoxon_p_raw"].to_numpy(),
    method="holm"
)[1]

summary["permutation_p_holm"] = multipletests(
    summary["permutation_p_raw"].to_numpy(),
    method="holm"
)[1]

summary["wilcoxon_significant_0.05"] = (
    summary["wilcoxon_p_holm"] < 0.05
)

summary["permutation_significant_0.05"] = (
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
    bootstrap_columns
).to_csv(
    BOOT_OUT,
    index=False
)

# ============================================================
# DISPLAY
# ============================================================

print()
print("PAIRED RESULTS")
print("-" * 80)

display_columns = [
    "metric",
    "R3_mean",
    "R4_mean",
    "delta_R4_minus_R3",
    "bootstrap_ci_2.5",
    "bootstrap_ci_97.5",
    "wilcoxon_p_holm",
    "permutation_p_holm",
    "cohen_dz",
]

print(
    summary[display_columns].to_string(
        index=False
    )
)

print()
print("Saved:")
print(SUMMARY_OUT)
print(BOOT_OUT)

print()
print(
    "Interpretation rule: positive delta means R4 > R3; "
    "negative delta means R4 < R3."
)

print(
    "Statistical inference is paired because both models were "
    "evaluated on the same images/references."
)

print(
    "Bootstrap resampling is grouped by report/study."
)
