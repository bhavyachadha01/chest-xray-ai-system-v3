from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

def find_file(names):
    for name in names:
        matches = list(ROOT.rglob(name))
        if matches:
            return matches[0]
    return None


def find_col(df, names):
    lookup = {c.lower(): c for c in df.columns}

    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def get_counts(path):

    if path is None:
        return None, None

    df = pd.read_csv(path)

    image_col = find_col(
        df,
        ["image_id", "image", "filename", "image_name"]
    )

    study_col = find_col(
        df,
        ["study_id", "study", "report_file", "report_id"]
    )

    images = (
        int(df[image_col].nunique())
        if image_col
        else len(df)
    )

    studies = (
        int(df[study_col].nunique())
        if study_col
        else None
    )

    return images, studies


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


# ------------------------------------------------------------
# IU X-RAY INTERNAL CLASSIFIER SPLITS
# ------------------------------------------------------------

train_file = find_file([
    "classifier_aligned_train.csv",
    "aligned_classifier_train.csv"
])

val_file = find_file([
    "classifier_aligned_val.csv",
    "aligned_classifier_val.csv"
])

test_file = find_file([
    "classifier_aligned_test.csv",
    "aligned_classifier_test.csv"
])


train_images, train_studies = get_counts(train_file)
val_images, val_studies = get_counts(val_file)
test_images, test_studies = get_counts(test_file)


def format_internal(images, studies):

    if images is None:
        return "Not recovered"

    if studies is None:
        return f"{images} images"

    return f"{images} images / {studies} studies"


rows = [
    [
        "IU X-Ray (Open-I)",
        "Training",
        format_internal(
            train_images,
            train_studies
        ),
        "Model training"
    ],
    [
        "IU X-Ray (Open-I)",
        "Validation",
        format_internal(
            val_images,
            val_studies
        ),
        "Model selection / thresholds"
    ],
    [
        "IU X-Ray (Open-I)",
        "Internal Test",
        format_internal(
            test_images,
            test_studies
        ),
        "Frozen internal evaluation"
    ],
    [
        "NIH ChestX-ray14",
        "Training",
        "Not used",
        "External dataset only"
    ],
    [
        "NIH ChestX-ray14",
        "Validation",
        "Not used",
        "No model selection"
    ],
    [
        "NIH ChestX-ray14",
        "External Test",
        "25,596 images / 2,797 patients",
        "Frozen external validation"
    ],
]


print()
print("Dataset Utilization for Model Development and Evaluation")
print()

borderless_table(
    [
        "Dataset",
        "Stage",
        "Data Used",
        "Purpose"
    ],
    rows
)

print()
print(
    "IU X-Ray (Open-I): Used for internal model development "
    "and evaluation."
)

print(
    "NIH ChestX-ray14: Used only for external validation; "
    "not used for training, threshold selection, or model selection."
)
