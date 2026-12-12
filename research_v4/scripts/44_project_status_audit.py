from pathlib import Path
import pandas as pd

checks = {
    # Classifier
    "V4 focal checkpoint":
        "models/research_v4/densenet121_focal_standard_seed42_ep5.pth",

    "V4 focal history":
        "research_v4/results/training/densenet121_focal_standard_seed42_ep5_history.csv",

    "Weighted BCE checkpoint":
        "models/research_v4/densenet121_weighted_bce_standard_seed42_ep5.pth",

    # Transformer
    "Transformer model":
        "research_v4/caption/transformer_model.py",

    "Transformer trainer":
        "research_v4/caption/train_transformer.py",

    "Transformer generator":
        "research_v4/caption/generate_transformer.py",

    "Transformer evaluator":
        "research_v4/caption/evaluate_transformer.py",

    # Transformer data
    "Transformer train CSV":
        "research_v4/caption/data/transformer_train.csv",

    "Transformer val CSV":
        "research_v4/caption/data/transformer_val.csv",

    "Transformer test CSV":
        "research_v4/caption/data/transformer_test.csv",

    "Transformer train tokens":
        "research_v4/caption/data/transformer_train_tokens.npy",

    "Transformer val tokens":
        "research_v4/caption/data/transformer_val_tokens.npy",

    "Transformer test tokens":
        "research_v4/caption/data/transformer_test_tokens.npy",

    # Aligned classifier
    "Aligned classifier train":
        "research_v4/caption/aligned_classifier/aligned_classifier_train.csv",

    "Aligned classifier val":
        "research_v4/caption/aligned_classifier/aligned_classifier_val.csv",

    "Aligned classifier test":
        "research_v4/caption/aligned_classifier/aligned_classifier_test.csv",

    # OOF
    "OOF assignments":
        "research_v4/caption/oof_guidance/oof_fold_assignments.csv",

    "OOF protocol":
        "research_v4/caption/oof_guidance/audit/oof_protocol.json",

    "OOF merger":
        "research_v4/scripts/41_merge_oof_predictions.py",

    # Guided
    "Guided train skeleton":
        "research_v4/caption/guided_v2/guided_train_skeleton.csv",

    "Guided val skeleton":
        "research_v4/caption/guided_v2/guided_val_skeleton.csv",

    "Guided test skeleton":
        "research_v4/caption/guided_v2/guided_test_skeleton.csv",

    "Final guided builder":
        "research_v4/scripts/42_build_final_guided_data.py",

    # Historical captions
    "Baseline LSTM checkpoint":
        "models/best_model.pth",

    "Attention LSTM checkpoint":
        "models/best_attention_model.pth",

    "Historical predictions":
        "results/generated_reports/test_predictions.csv",

    # Registry
    "Research evidence registry":
        "research_v4/results/research_evidence_registry.csv",
}

rows = []

print("=" * 90)
print("PROJECT IMPLEMENTATION STATUS")
print("=" * 90)

for name, filename in checks.items():

    path = Path(filename)

    status = (
        "READY"
        if path.exists()
        else "PENDING"
    )

    size = (
        path.stat().st_size
        if path.exists() and path.is_file()
        else None
    )

    rows.append({
        "component": name,
        "status": status,
        "path": filename,
        "size_bytes": size
    })

    print(
        f"{status:8s} | {name}"
    )

df = pd.DataFrame(rows)

output = Path(
    "research_v4/results/project_implementation_status.csv"
)

df.to_csv(
    output,
    index=False
)

print("\n" + "=" * 90)

print(
    "READY:",
    int((df["status"] == "READY").sum())
)

print(
    "PENDING:",
    int((df["status"] == "PENDING").sum())
)

print("\nSaved:")
print(output)

print("\nNo training was started.")
