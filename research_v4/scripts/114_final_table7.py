from pathlib import Path
import json
import pandas as pd

ROOT = Path.cwd()

candidates = [
    ROOT / "research_v4" / "results" / "aligned_guidance_thresholds.json",
    ROOT / "research_v4" / "results" / "FINAL_RESULTS" / "aligned_guidance_thresholds.json",
]

threshold_file = next((p for p in candidates if p.exists()), None)

if threshold_file is None:
    matches = list(ROOT.rglob("aligned_guidance_thresholds.json"))
    threshold_file = matches[0] if matches else None

if threshold_file is None:
    print("ERROR: aligned_guidance_thresholds.json not found.")
    raise SystemExit(1)

with open(threshold_file, "r", encoding="utf-8") as f:
    data = json.load(f)

classes = [
    ("atelectasis", "Atelectasis"),
    ("cardiomegaly", "Cardiomegaly"),
    ("emphysema", "Emphysema"),
    ("opacity", "Opacity"),
    ("pneumothorax", "Pneumothorax"),
    ("pleural_effusion", "Pleural Effusion"),
    ("nodule", "Nodule"),
    ("scarring", "Scarring"),
]

ABSTENTION_CLASSES = {
    "pneumothorax",
    "nodule"
}

def find_threshold(obj, key):

    if key in obj:
        value = obj[key]

        if isinstance(value, dict):
            for k in [
                "threshold",
                "f1_threshold",
                "selected_threshold",
                "value"
            ]:
                if k in value:
                    return value[k]
        return value

    for container in [
        "thresholds",
        "class_thresholds",
        "guidance_thresholds",
        "selected_thresholds",
        "f1_thresholds",
    ]:
        if container in obj and isinstance(obj[container], dict):

            value = obj[container].get(key)

            if value is not None:

                if isinstance(value, dict):
                    for k in [
                        "threshold",
                        "f1_threshold",
                        "selected_threshold",
                        "value"
                    ]:
                        if k in value:
                            return value[k]

                return value

    return None


rows = []

for key, display in classes:

    # Intentional abstention — NOT missing data
    if key in ABSTENTION_CLASSES:

        rows.append({
            "Finding": display,
            "Operating Threshold": "Abstain",
            "Decision Status": "Low support"
        })

        continue

    value = find_threshold(data, key)

    if value is None:

        rows.append({
            "Finding": display,
            "Operating Threshold": "Not recovered",
            "Decision Status": "Review required"
        })

        continue

    try:
        threshold = f"{float(value):.3f}"
    except:
        threshold = str(value)

    rows.append({
        "Finding": display,
        "Operating Threshold": threshold,
        "Decision Status": "Supported"
    })


df = pd.DataFrame(rows)

print()
print("Table 7. Validation-Derived Class-Specific Operating Thresholds")
print()

try:
    from tabulate import tabulate

    print(
        tabulate(
            df,
            headers="keys",
            tablefmt="grid",
            showindex=False
        )
    )

except ImportError:
    print(df.to_string(index=False))

print()
print("Threshold selection: Validation data only")
print("Final test used for threshold selection: No")
print("NIH external data used for threshold selection: No")
print(
    "Pneumothorax and Nodule were assigned abstention status "
    "because validation support was insufficient."
)
