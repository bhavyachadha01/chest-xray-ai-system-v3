from pathlib import Path
import pandas as pd

ROOT = Path(".")
OUT = Path("research_v4/results")
OUT.mkdir(parents=True, exist_ok=True)

expected = [
    # Classifier evidence
    ("V4 focal checkpoint",
     "models/research_v4/densenet121_focal_standard_seed42_ep5.pth"),

    ("V4 focal validation",
     "research_v4/results/evaluation/densenet121_focal_standard_seed42_ep5_val_summary.csv"),

    ("Weighted BCE checkpoint",
     "models/research_v4/densenet121_weighted_bce_standard_seed42_ep5.pth"),

    ("Weighted BCE validation",
     "research_v4/results/evaluation/densenet121_weighted_bce_standard_seed42_ep5_val_summary.csv"),

    ("Asymmetric checkpoint",
     "models/research_v4/densenet121_asymmetric_standard_seed42_ep5.pth"),

    ("Standard BCE checkpoint",
     "models/research_v4/densenet121_bce_standard_seed42_ep5.pth"),

    ("Balanced BCE checkpoint",
     "models/research_v4/densenet121_bce_balanced_seed42_ep5.pth"),

    ("ResNet50 checkpoint",
     "models/research_v4/resnet50_weighted_bce_standard_seed42_ep5.pth"),

    ("EfficientNet checkpoint",
     "models/research_v4/efficientnet_b0_weighted_bce_standard_seed42_ep5.pth"),

    # OOF
    ("OOF fold assignments",
     "research_v4/caption/oof_guidance/oof_fold_assignments.csv"),

    ("OOF Fold 1 predictions",
     "research_v4/caption/oof_guidance/predictions/fold_1_predictions.csv"),

    ("OOF Fold 2 predictions",
     "research_v4/caption/oof_guidance/predictions/fold_2_predictions.csv"),

    ("OOF Fold 3 predictions",
     "research_v4/caption/oof_guidance/predictions/fold_3_predictions.csv"),

    ("OOF Fold 4 predictions",
     "research_v4/caption/oof_guidance/predictions/fold_4_predictions.csv"),

    ("OOF Fold 5 predictions",
     "research_v4/caption/oof_guidance/predictions/fold_5_predictions.csv"),

    ("Final OOF guidance",
     "research_v4/caption/oof_guidance/final/oof_classifier_guidance.csv"),

    # Caption models
    ("Baseline LSTM checkpoint",
     "models/best_model.pth"),

    ("Attention LSTM checkpoint",
     "models/best_attention_model.pth"),

    ("Transformer checkpoint",
     "models/research_v4/caption/densenet_transformer_seed42_ep5.pth"),

    ("Baseline matched validation",
     "research_v4/results/caption_comparison/baseline_lstm_val_summary.csv"),

    ("Attention matched validation",
     "research_v4/results/caption_comparison/attention_lstm_val_summary.csv"),

    ("Transformer validation",
     "research_v4/results/caption_comparison/transformer_val_summary.csv"),

    ("Guided Transformer validation",
     "research_v4/results/caption_comparison/guided_transformer_val_summary.csv"),

    # External / clinical
    ("NIH mapping",
     "research_v4/external/nih_label_mapping.csv"),

    ("External validation results",
     "research_v4/results/external/external_validation_summary.csv"),

    ("CheXbert results",
     "research_v4/results/clinical_caption/chexbert_summary.csv"),

    ("RadGraph results",
     "research_v4/results/clinical_caption/radgraph_summary.csv"),

    # Paper tables
    ("Classifier comparison table",
     "research_v4/results/paper_tables/classifier_validation_comparison.csv")
]

rows = []

for item, filename in expected:

    path = ROOT / filename

    rows.append({
        "evidence": item,
        "status":
            "DONE"
            if path.exists()
            else "PENDING",
        "path": filename
    })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "final_research_evidence_inventory.csv",
    index=False
)

print("=" * 90)
print("FINAL RESEARCH EVIDENCE INVENTORY")
print("=" * 90)

print(
    df.to_string(
        index=False
    )
)

print("\nSUMMARY")
print("-" * 50)

print(
    df["status"]
    .value_counts()
    .to_string()
)

print("\nRemaining evidence:")
print(
    int(
        (df["status"] == "PENDING").sum()
    )
)

print("\nSaved:")
print(
    OUT /
    "final_research_evidence_inventory.csv"
)

print("\nNo training or inference was performed.")
