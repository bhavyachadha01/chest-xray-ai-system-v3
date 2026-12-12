from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("research_v4/results/evaluation")
OUT = Path("research_v4/results/final_statistics")
OUT.mkdir(parents=True, exist_ok=True)

NAME = "aligned_resnet50_weighted_bce_standard_seed42_ep5_FINAL_TEST"

y = np.load(ROOT / f"{NAME}_test_labels.npy").astype(int)
p = np.load(ROOT / f"{NAME}_test_probabilities.npy")
ids = pd.read_csv(ROOT / f"{NAME}_test_image_ids.csv")

if y.shape != (388, 8):
    raise ValueError(f"Unexpected labels: {y.shape}")

if p.shape != (388, 8):
    raise ValueError(f"Unexpected probabilities: {p.shape}")

if len(ids) != 388:
    raise ValueError(f"Unexpected IDs: {len(ids)}")

studies = ids["report_file"].astype(str).to_numpy()
unique_studies = np.unique(studies)

def macro_metrics(yy, pp):
    aps, aucs = [], []

    for c in range(8):
        labels = yy[:, c]

        if len(np.unique(labels)) < 2:
            continue

        aps.append(
            average_precision_score(labels, pp[:, c])
        )
        aucs.append(
            roc_auc_score(labels, pp[:, c])
        )

    return np.mean(aps), np.mean(aucs)

point_ap, point_auc = macro_metrics(y, p)

rng = np.random.default_rng(42)
records = []

for repetition in range(2000):

    sampled_studies = rng.choice(
        unique_studies,
        size=len(unique_studies),
        replace=True
    )

    # Preserve multiplicity when a study is sampled repeatedly.
    indices = np.concatenate([
        np.where(studies == study)[0]
        for study in sampled_studies
    ])

    ap, auc = macro_metrics(
        y[indices],
        p[indices]
    )

    records.append({
        "macro_AP": ap,
        "macro_AUROC": auc
    })

boot = pd.DataFrame(records)

summary = pd.DataFrame([
    {
        "metric": "macro_AP",
        "point_estimate": point_ap,
        "ci_2.5": boot["macro_AP"].quantile(0.025),
        "ci_97.5": boot["macro_AP"].quantile(0.975),
        "bootstrap_repetitions": len(boot)
    },
    {
        "metric": "macro_AUROC",
        "point_estimate": point_auc,
        "ci_2.5": boot["macro_AUROC"].quantile(0.025),
        "ci_97.5": boot["macro_AUROC"].quantile(0.975),
        "bootstrap_repetitions": len(boot)
    }
])

boot.to_csv(
    OUT / "final_classifier_test_bootstrap_samples.csv",
    index=False
)

summary.to_csv(
    OUT / "final_classifier_test_bootstrap_summary.csv",
    index=False
)

print("=" * 80)
print("FROZEN FINAL TEST — STUDY-LEVEL BOOTSTRAP")
print("=" * 80)
print("Images:", len(y))
print("Studies:", len(unique_studies))
print("Repetitions:", len(boot))

print("\nRESULTS")
print(summary.to_string(index=False))

print("\nIMPORTANT")
print("These are FINAL TEST results.")
print("No model or threshold tuning is permitted from these results.")
print("Resampling unit: report_file/study.")
print("Patient-level independence remains unverified.")
