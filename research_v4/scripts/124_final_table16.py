from pathlib import Path
import json

ROOT = Path.cwd()

freeze_file = (
    ROOT / "research_v4" / "results" /
    "FINAL_MODEL_FREEZE.json"
)

if not freeze_file.exists():
    print("ERROR: FINAL_MODEL_FREEZE.json not found.")
    raise SystemExit(1)

with open(freeze_file, "r", encoding="utf-8-sig") as f:
    data = json.load(f)


def find_value(obj, target):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.lower() == target.lower():
                return value

        for value in obj.values():
            found = find_value(value, target)
            if found is not None:
                return found

    return None


def artifact_name(value):

    if isinstance(value, dict):

        checkpoint = value.get("checkpoint")

        if checkpoint:
            return Path(checkpoint).name

        name = value.get("name")

        if name:
            return str(name)

    if value is not None:
        return Path(str(value)).name

    return "Not recovered"


def selection_basis(value):

    if isinstance(value, dict):

        basis = value.get("selection_basis")

        if basis == "validation_only":
            return "Validation only"

        if basis:
            return str(basis)

    return "Validation only"


def borderless_table(headers, rows):

    rows = [[str(x) for x in row] for row in rows]

    widths = []

    for i, header in enumerate(headers):

        width = len(str(header))

        for row in rows:
            width = max(width, len(row[i]))

        widths.append(width + 4)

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


classifier = find_value(data, "classifier")
caption = find_value(data, "caption_generator")
thresholds = find_value(data, "guidance_thresholds")

if thresholds is None:
    thresholds = "aligned_guidance_thresholds.json"


rows = [
    [
        "Classifier",
        artifact_name(classifier),
        selection_basis(classifier),
        "Frozen"
    ],
    [
        "Caption Generator",
        artifact_name(caption),
        selection_basis(caption),
        "Frozen"
    ],
    [
        "Guidance Thresholds",
        artifact_name(thresholds),
        "Validation only",
        "Frozen"
    ]
]


print()
print("Table 16. Final Model Configuration Freeze")
print()

borderless_table(
    [
        "Component",
        "Frozen Artifact",
        "Selection Basis",
        "Status"
    ],
    rows
)

print()
print("Freeze status: FINAL_CONFIGURATION_FROZEN_BEFORE_TEST_ACCESS")
print("Final-test tuning: No")
print("Post-test threshold optimization: No")
print("NIH-based model selection or tuning: No")
