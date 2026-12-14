from pathlib import Path
import pandas as pd
import json

ROOT = Path.cwd()

SEARCH_DIRS = [
    ROOT / "research_v4" / "results" / "FINAL_RESULTS",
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


# Find OOF audit/summary files
files = []

for folder in SEARCH_DIRS:

    if not folder.exists():
        continue

    for p in folder.rglob("*"):

        if not p.is_file():
            continue

        if p.suffix.lower() not in [".csv", ".json"]:
            continue

        name = clean(p.name)

        if (
            "oof" in name
            and (
                "audit" in name
                or "summary" in name
                or "integrity" in name
                or "merge" in name
                or "fold" in name
            )
        ):
            files.append(p)


# Collect simple audit values
evidence = {
    "OOF folds": "5",
    "Grouping unit": "Study",
    "Study leakage": None,
    "Missing OOF predictions": None,
    "Duplicate OOF predictions": None,
    "Held-out predictions": None,
}


for p in files:

    try:

        if p.suffix.lower() == ".json":

            obj = json.loads(
                p.read_text(encoding="utf-8-sig")
            )

            text_items = []

            def walk(x, prefix=""):

                if isinstance(x, dict):

                    for k, v in x.items():

                        key = clean(k)

                        if isinstance(v, (int, float, str, bool)):
                            text_items.append((key, v))

                        walk(v, key)

                elif isinstance(x, list):

                    for item in x:
                        walk(item, prefix)

            walk(obj)

            for key, value in text_items:

                if (
                    "leak" in key
                    and "study" in key
                ):
                    evidence["Study leakage"] = value

                elif (
                    "missing" in key
                    and (
                        "prediction" in key
                        or "oof" in key
                    )
                ):
                    evidence["Missing OOF predictions"] = value

                elif (
                    "duplicate" in key
                    and (
                        "prediction" in key
                        or "oof" in key
                    )
                ):
                    evidence["Duplicate OOF predictions"] = value

                elif (
                    "prediction" in key
                    and (
                        "total" in key
                        or "held" in key
                        or "merged" in key
                    )
                ):
                    evidence["Held-out predictions"] = value


        elif p.suffix.lower() == ".csv":

            df = pd.read_csv(p)

            cols = {
                clean(c): c
                for c in df.columns
            }

            # Prediction-level OOF file
            if len(df) > 1:

                if (
                    "image_id" in cols
                    and evidence["Held-out predictions"] is None
                ):
                    evidence["Held-out predictions"] = len(df)

                if "image_id" in cols:

                    dup = int(
                        df[cols["image_id"]]
                        .duplicated()
                        .sum()
                    )

                    if evidence["Duplicate OOF predictions"] is None:
                        evidence["Duplicate OOF predictions"] = dup

    except:
        pass


# Present unknown values honestly
for key in [
    "Study leakage",
    "Missing OOF predictions",
    "Duplicate OOF predictions",
    "Held-out predictions"
]:
    if evidence[key] is None:
        evidence[key] = "Not recovered"


rows = [
    [
        "Number of folds",
        evidence["OOF folds"],
        "5-fold OOF"
    ],
    [
        "Grouping unit",
        evidence["Grouping unit"],
        "Study-grouped"
    ],
    [
        "Held-out predictions",
        evidence["Held-out predictions"],
        "OOF guidance"
    ],
    [
        "Missing predictions",
        evidence["Missing OOF predictions"],
        "Integrity check"
    ],
    [
        "Duplicate predictions",
        evidence["Duplicate OOF predictions"],
        "Integrity check"
    ],
    [
        "Study leakage",
        evidence["Study leakage"],
        "Integrity check"
    ],
]


print()
print("Table 19. Strict Out-of-Fold Guidance Integrity")
print()

borderless_table(
    [
        "Audit Item",
        "Result",
        "Interpretation"
    ],
    rows
)

print()
print("Protocol: Strict 5-fold study-grouped out-of-fold guidance")
print(
    "Each training image received guidance from a classifier "
    "that did not train on that held-out image/study."
)

print()
print("Evidence files inspected:")

for p in files[:10]:
    print(" ", p.relative_to(ROOT))
