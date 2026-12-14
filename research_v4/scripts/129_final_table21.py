from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

RESULT_DIRS = [
    ROOT / "research_v4" / "results" / "FINAL_RESULTS",
    ROOT / "research_v4" / "results" / "caption",
    ROOT / "research_v4" / "results",
]

def borderless_table(headers, rows):
    rows = [[str(x) for x in row] for row in rows]

    widths = []
    for i, header in enumerate(headers):
        width = len(str(header))
        for row in rows:
            width = max(width, len(row[i]))
        widths.append(width + 5)

    print("".join(
        str(headers[i]).center(widths[i])
        for i in range(len(headers))
    ))

    for row in rows:
        print("".join(
            row[i].center(widths[i])
            for i in range(len(headers))
        ))


# ------------------------------------------------------------
# FIND R3 AND R4 VALIDATION SUMMARY FILES
# ------------------------------------------------------------

files = []

for folder in RESULT_DIRS:
    if not folder.exists():
        continue

    for p in folder.rglob("*.csv"):
        name = p.name.lower()

        if (
            "val" in name
            and "summary" in name
            and (
                "transformer" in name
                or "caption" in name
            )
        ):
            files.append(p)


def find_model_file(guided):

    candidates = []

    for p in files:
        name = p.name.lower()

        if guided:
            if "guided_transformer" in name:
                candidates.append(p)
        else:
            if (
                "transformer" in name
                and "guided_transformer" not in name
            ):
                candidates.append(p)

    # Prefer FINAL_RESULTS
    for p in candidates:
        if "final_results" in str(p).lower():
            return p

    return candidates[0] if candidates else None


r3_file = find_model_file(False)
r4_file = find_model_file(True)


if r3_file is None or r4_file is None:
    print("ERROR: R3/R4 validation summary files not found.")
    print()
    print("Candidates:")
    for p in files:
        print(" ", p.relative_to(ROOT))
    raise SystemExit(1)


r3 = pd.read_csv(r3_file).iloc[0]
r4 = pd.read_csv(r4_file).iloc[0]


def get(row, *names):
    for name in names:
        if name in row.index:
            return row[name]
    return None


def make_row(name, r):

    abnormal = get(
        r,
        "abnormal_labelled_images",
        "abnormal_labeled_images"
    )

    false_normals = get(
        r,
        "potential_false_normal_captions",
        "false_normal_cases"
    )

    rate = get(
        r,
        "potential_false_normal_rate",
        "false_normal_rate"
    )

    return [
        name,
        int(abnormal) if abnormal is not None else "N/A",
        int(false_normals) if false_normals is not None else "N/A",
        f"{float(rate):.4f}" if rate is not None else "N/A"
    ]


rows = [
    make_row("R3 - Independent Transformer", r3),
    make_row("R4 - Guided Transformer", r4),
]


print()
print("Table 21. False-Normal Caption Analysis")
print()

borderless_table(
    [
        "Model",
        "Abnormal Images",
        "False-Normal Captions",
        "False-Normal Rate"
    ],
    rows
)

print()

# Calculate reduction if values are available
r3_rate = get(
    r3,
    "potential_false_normal_rate",
    "false_normal_rate"
)

r4_rate = get(
    r4,
    "potential_false_normal_rate",
    "false_normal_rate"
)

if r3_rate is not None and r4_rate is not None:

    absolute_reduction = float(r3_rate) - float(r4_rate)

    relative_reduction = (
        absolute_reduction / float(r3_rate)
    ) * 100

    print(
        f"Absolute false-normal rate reduction: "
        f"{absolute_reduction:.4f}"
    )

    print(
        f"Relative reduction: "
        f"{relative_reduction:.2f}%"
    )

print()
print("Evaluation: Matched validation population")
print("R3: Transformer without classifier guidance")
print("R4: Transformer with classifier-derived guidance")
print(
    "False-normal analysis is an automated failure analysis, "
    "not radiologist adjudication."
)
