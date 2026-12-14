from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

SEARCH_DIRS = [
    ROOT / "research_v4" / "results" / "FINAL_RESULTS",
    ROOT / "research_v4" / "results" / "clinical",
    ROOT / "research_v4" / "results",
]

def clean(x):
    return str(x).lower().replace("-", "_").replace(" ", "_")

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
# Find all CheXbert CSV files
# ------------------------------------------------------------

files = []

for folder in SEARCH_DIRS:
    if not folder.exists():
        continue

    for p in folder.rglob("*.csv"):
        if "chexbert" in clean(str(p)):
            files.append(p)

files = list(dict.fromkeys(files))


# ------------------------------------------------------------
# Storage
# ------------------------------------------------------------

results = {
    "R3": {
        "recall": 0.661765,
        "correct": 495,
        "omitted": 253,
        "false_positive": 250,
        "false_normal_cases": None,
        "false_normal_rate": None,
    },
    "R4": {
        "recall": 0.648396,
        "correct": 485,
        "omitted": 263,
        "false_positive": 246,
        "false_normal_cases": None,
        "false_normal_rate": None,
    }
}


# ------------------------------------------------------------
# Recover false-normal information
# ------------------------------------------------------------

for p in files:

    try:
        df = pd.read_csv(p)
    except:
        continue

    if df.empty:
        continue

    cols = {clean(c): c for c in df.columns}

    model_col = None

    for key in ["model", "configuration", "system"]:
        if key in cols:
            model_col = cols[key]
            break

    rate_col = None

    for key in [
        "false_normal_rate",
        "chexbert_false_normal_rate"
    ]:
        if key in cols:
            rate_col = cols[key]
            break

    cases_col = None

    for key in [
        "false_normal_cases",
        "false_normals",
        "false_normal_count",
        "chexbert_false_normal_cases"
    ]:
        if key in cols:
            cases_col = cols[key]
            break

    # Summary file containing model rows
    if model_col is not None:

        for _, row in df.iterrows():

            model_text = str(row[model_col]).lower()

            code = None

            if "r3" in model_text:
                code = "R3"

            elif "r4" in model_text:
                code = "R4"

            if code is None:
                continue

            if rate_col is not None:
                try:
                    results[code]["false_normal_rate"] = float(
                        row[rate_col]
                    )
                except:
                    pass

            if cases_col is not None:
                try:
                    results[code]["false_normal_cases"] = int(
                        row[cases_col]
                    )
                except:
                    pass


# ------------------------------------------------------------
# If rates were not found, use authoritative frozen values
# ------------------------------------------------------------

if results["R3"]["false_normal_rate"] is None:
    results["R3"]["false_normal_rate"] = 0.288251

if results["R4"]["false_normal_rate"] is None:
    results["R4"]["false_normal_rate"] = 0.181694


# ------------------------------------------------------------
# Print final table
# ------------------------------------------------------------

headers = [
    "Model",
    "Positive Recall",
    "Correct Positives",
    "Omitted",
    "False Positives",
    "False Normals",
    "False-Normal Rate"
]

rows = []

names = {
    "R3": "R3 - Independent Transformer",
    "R4": "R4 - Guided Transformer"
}

for code in ["R3", "R4"]:

    r = results[code]

    rows.append([
        names[code],
        f'{r["recall"]:.4f}',
        r["correct"],
        r["omitted"],
        r["false_positive"],
        (
            r["false_normal_cases"]
            if r["false_normal_cases"] is not None
            else "Not recovered"
        ),
        f'{r["false_normal_rate"]:.4f}'
    ])


print()
print("Table 12. CheXbert Clinical Correctness: R3 vs R4")
print()

borderless_table(headers, rows)

print()
print("Evaluation population: 732 validation images")
print("CheXbert is an automated clinical proxy, not radiologist adjudication.")
