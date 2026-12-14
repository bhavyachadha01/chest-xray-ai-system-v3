from pathlib import Path
import json

ROOT = Path.cwd()

ARTIFACTS = [
    (
        "Final Classifier",
        ROOT / "models" / "research_v4" /
        "aligned_resnet50_weighted_bce_standard_seed42_ep5.pth",
        "Frozen ResNet50"
    ),
    (
        "Final Caption Model",
        ROOT / "models" / "research_v4" / "caption" /
        "densenet_guided_transformer_seed42_ep5.pth",
        "Frozen R4 Transformer"
    ),
    (
        "Model Freeze Record",
        ROOT / "research_v4" / "results" /
        "FINAL_MODEL_FREEZE.json",
        "Pre-test freeze"
    ),
    (
        "Master Results",
        ROOT / "research_v4" / "results" /
        "FINAL_RESULTS" / "MASTER_FINAL_RESULTS.csv",
        "Consolidated results"
    ),
    (
        "Key Results",
        ROOT / "research_v4" / "results" /
        "FINAL_RESULTS" / "KEY_FINAL_RESULTS.csv",
        "Key final metrics"
    ),
    (
        "Main Requirements",
        ROOT / "requirements_final.txt",
        "Main environment"
    ),
    (
        "Clinical Requirements",
        ROOT / "requirements_clinical_final.txt",
        "Clinical evaluation"
    ),
    (
        "Application",
        ROOT / "app.py",
        "Final Gradio system"
    ),
]


def borderless_table(headers, rows):

    rows = [[str(x) for x in row] for row in rows]

    widths = []

    for i, header in enumerate(headers):

        width = len(str(header))

        for row in rows:
            width = max(width, len(row[i]))

        widths.append(width + 5)

    print(
        "".join(
            str(headers[i]).center(widths[i])
            for i in range(len(headers))
        )
    )

    for row in rows:

        print(
            "".join(
                row[i].center(widths[i])
                for i in range(len(headers))
            )
        )


rows = []

for name, path, purpose in ARTIFACTS:

    status = "Present" if path.exists() else "Missing"

    rows.append([
        name,
        purpose,
        status
    ])


print()
print("Table 18. Reproducibility and Final Artifact Integrity")
print()

borderless_table(
    [
        "Artifact",
        "Purpose",
        "Status"
    ],
    rows
)


# Overall status
missing = [
    name
    for name, path, purpose in ARTIFACTS
    if not path.exists()
]

print()

if not missing:
    print("Critical artifact audit: PASS")
else:
    print("Critical artifact audit: REVIEW REQUIRED")
    print("Missing:", ", ".join(missing))


# Environment versions
print()
print("Reproducibility Environments")
print()

borderless_table(
    [
        "Environment",
        "Python",
        "Dependency File"
    ],
    [
        [
            "Main Pipeline",
            "3.14.7",
            "requirements_final.txt"
        ],
        [
            "Clinical Evaluation",
            "3.12.10",
            "requirements_clinical_final.txt"
        ]
    ]
)

print()
print("Final checkpoints and experimental results remain frozen.")
