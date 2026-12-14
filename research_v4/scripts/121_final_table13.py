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


# Find RadGraph comparison file
files = []

for folder in SEARCH_DIRS:

    if not folder.exists():
        continue

    for p in folder.rglob("*.csv"):

        if "radgraph" in clean(str(p)):
            files.append(p)

files = list(dict.fromkeys(files))

selected = None
df = None

for p in files:

    try:
        temp = pd.read_csv(p)

        text = (
            " ".join(map(str, temp.columns))
            + " "
            + temp.astype(str).to_string()
        ).lower()

        if "r3" in text and "r4" in text:

            selected = p
            df = temp

            if "final_results" in clean(str(p)):
                break

    except:
        pass


if df is None:

    print()
    print("Table 13. RadGraph Clinical-Structure Evaluation: R3 vs R4")
    print()
    print("RadGraph comparison file was not automatically identified.")
    print()
    print("Available RadGraph files:")

    for p in files:
        print(" -", p.relative_to(ROOT))

    raise SystemExit(1)


columns = {
    clean(c): c
    for c in df.columns
}


def find_col(names):

    for name in names:

        key = clean(name)

        if key in columns:
            return columns[key]

    return None


model_col = find_col([
    "model",
    "configuration",
    "system"
])

observations_col = find_col([
    "mean_generated_observations",
    "mean_observations",
    "observations"
])

present_col = find_col([
    "mean_generated_present_observations",
    "mean_present_observations",
    "present_observations"
])

absent_col = find_col([
    "mean_generated_absent_observations",
    "mean_absent_observations",
    "absent_observations"
])

uncertain_col = find_col([
    "mean_generated_uncertain_observations",
    "mean_uncertain_observations",
    "uncertain_observations"
])

anatomy_col = find_col([
    "mean_generated_anatomy_entities",
    "mean_anatomy_entities",
    "anatomy_entities"
])

relations_col = find_col([
    "mean_generated_relations",
    "mean_relations",
    "relations"
])


if model_col is None:

    print("ERROR: Model column not found.")
    print("Columns:", list(df.columns))
    raise SystemExit(1)


headers = [
    "Model",
    "Observations",
    "Present",
    "Absent",
    "Uncertain",
    "Anatomy",
    "Relations"
]

rows = []

names = {
    "r3": "R3 - Independent Transformer",
    "r4": "R4 - Guided Transformer"
}

for code in ["r3", "r4"]:

    match = df[
        df[model_col]
        .astype(str)
        .str.lower()
        .str.contains(code, regex=False)
    ]

    if match.empty:
        continue

    r = match.iloc[0]

    def val(col):

        if col is None:
            return "N/A"

        try:
            return f"{float(r[col]):.4f}"
        except:
            return str(r[col])

    rows.append([
        names[code],
        val(observations_col),
        val(present_col),
        val(absent_col),
        val(uncertain_col),
        val(anatomy_col),
        val(relations_col)
    ])


print()
print("Table 13. RadGraph Clinical-Structure Evaluation: R3 vs R4")
print()

borderless_table(
    headers,
    rows
)

print()
print("Evaluation population: 732 validation images")
print("R3: Independent Transformer")
print("R4: Classifier-Guided Transformer")
print("RadGraph is an automated clinical proxy, not radiologist adjudication.")

if selected is not None:
    print("Source:", selected.relative_to(ROOT))
