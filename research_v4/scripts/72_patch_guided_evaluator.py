from pathlib import Path

p = Path("research_v4/caption/evaluate_guided_transformer.py")
s = p.read_text(encoding="utf-8-sig")

# Guided validation data instead of ordinary transformer validation data.
s = s.replace(
'''    df = pd.read_csv(
        DATA / f"transformer_{args.split}.csv"
    )''',
'''    if args.split != "val":
        raise ValueError(
            "Guided test evaluation is blocked until final model freeze."
        )

    df = pd.read_csv(
        ROOT /
        "research_v4/caption/guided_v2/"
        "guided_transformer_val.csv"
    )'''
)

# Require guided checkpoint rather than reject it.
s = s.replace(
'''    if inference.guided:
        raise ValueError(
            "Guided evaluation requires a separate "
            "verified classifier guidance pipeline."
        )''',
'''    if not inference.guided:
        raise ValueError(
            "Expected a guided Transformer checkpoint."
        )

    if len(df) != 732:
        raise ValueError(
            f"Expected 732 validation images, got {len(df)}"
        )'''
)

# Replace unguided generation with verified classifier guidance.
s = s.replace(
'''        generated = inference.generate_report(
            image_path
        )''',
'''        finding_scores = np.array([
            getattr(row, f"{disease}_score")
            for disease in CLASSES
        ], dtype=np.float32)

        finding_support = np.array([
            getattr(row, f"{disease}_support")
            for disease in CLASSES
        ], dtype=np.float32)

        if not np.isfinite(finding_scores).all():
            raise ValueError(
                f"Invalid scores for {row.image_id}"
            )

        if not np.isin(
            finding_support,
            [0, 1]
        ).all():
            raise ValueError(
                f"Invalid support mask for {row.image_id}"
            )

        generated = inference.generate_report(
            image_path,
            finding_scores=finding_scores,
            finding_support=finding_support
        )'''
)

s = s.replace(
    'print("TRANSFORMER CAPTION EVALUATION")',
    'print("GUIDED TRANSFORMER CAPTION EVALUATION")'
)

p.write_text(
    s,
    encoding="utf-8"
)

print("Guided evaluator patched.")
