from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path.cwd()

def title(text):
    print("\n" + "=" * 100)
    print(text)
    print("=" * 100)

def subtitle(text):
    print("\n" + "-" * 100)
    print(text)
    print("-" * 100)

title(
    "RESEARCH PAPER EVIDENCE — TABLE 2\n"
    "DATA LEAKAGE, SPLIT INTEGRITY AND DUPLICATE AUDIT"
)

print("\nPurpose:")
print("Verify that train, validation and test populations do not share images or studies.")
print("Also inspect exact duplicate image content where image files are available.")

# ----------------------------------------------------------------------
# FIND FINAL ALIGNED DATASETS
# ----------------------------------------------------------------------

SEARCH_DIRS = [
    ROOT / "research_v4" / "caption" / "aligned_v2",
    ROOT / "research_v4" / "caption" / "data" / "aligned_v2",
    ROOT / "research_v4" / "caption" / "aligned",
    ROOT / "processed",
]

OPTIONS = {
    "train": [
        "classifier_aligned_train.csv",
        "aligned_classifier_train.csv",
        "aligned_train.csv",
    ],
    "val": [
        "classifier_aligned_val.csv",
        "aligned_classifier_val.csv",
        "aligned_val.csv",
    ],
    "test": [
        "classifier_aligned_test.csv",
        "aligned_classifier_test.csv",
        "aligned_test.csv",
    ],
}

def find_file(names):
    for directory in SEARCH_DIRS:
        if not directory.exists():
            continue

        for name in names:
            p = directory / name
            if p.exists():
                return p

    for name in names:
        matches = list(ROOT.rglob(name))
        if matches:
            return matches[0]

    return None

files = {
    split: find_file(names)
    for split, names in OPTIONS.items()
}

subtitle("TABLE 2A — DATASETS USED FOR LEAKAGE AUDIT")

for split, path in files.items():
    print(f"{split.upper():10s}: {path if path else 'NOT FOUND'}")

if any(v is None for v in files.values()):
    print("\nERROR: Required aligned split file not found.")
    raise SystemExit(1)

dfs = {
    split: pd.read_csv(path)
    for split, path in files.items()
}

# ----------------------------------------------------------------------
# COLUMN DETECTION
# ----------------------------------------------------------------------

def detect(df, names):
    mapping = {c.lower(): c for c in df.columns}

    for n in names:
        if n.lower() in mapping:
            return mapping[n.lower()]

    return None

image_cols = {}
study_cols = {}
path_cols = {}

for split, df in dfs.items():

    image_cols[split] = detect(
        df,
        ["image_id", "image", "image_name", "filename"]
    )

    study_cols[split] = detect(
        df,
        ["study_id", "study", "report_file", "report_id"]
    )

    path_cols[split] = detect(
        df,
        ["image_path", "path", "filepath", "file_path"]
    )

subtitle("TABLE 2B — IDENTIFIER COLUMNS USED")

for split in ["train", "val", "test"]:
    print(
        f"{split.upper():10s} | "
        f"Image ID = {image_cols[split]} | "
        f"Study ID = {study_cols[split]} | "
        f"Image path = {path_cols[split]}"
    )

# ----------------------------------------------------------------------
# BASIC DUPLICATE IDs WITHIN EACH SPLIT
# ----------------------------------------------------------------------

subtitle("TABLE 2C — WITHIN-SPLIT DUPLICATE IDENTIFIER AUDIT")

rows = []

for split in ["train", "val", "test"]:

    df = dfs[split]

    image_col = image_cols[split]
    study_col = study_cols[split]

    duplicate_image_ids = (
        int(df[image_col].duplicated().sum())
        if image_col else "N/A"
    )

    duplicate_study_rows = (
        int(df[study_col].duplicated().sum())
        if study_col else "N/A"
    )

    unique_images = (
        int(df[image_col].nunique())
        if image_col else len(df)
    )

    unique_studies = (
        int(df[study_col].nunique())
        if study_col else "N/A"
    )

    rows.append({
        "Split": split.capitalize(),
        "Rows": len(df),
        "Unique images": unique_images,
        "Duplicate image IDs": duplicate_image_ids,
        "Unique studies": unique_studies,
        "Repeated study rows": duplicate_study_rows,
    })

print(pd.DataFrame(rows).to_string(index=False))

print(
    "\nNOTE: Repeated study rows are NOT automatically leakage. "
    "A radiology study may contain multiple images."
)

# ----------------------------------------------------------------------
# CROSS-SPLIT IMAGE ID OVERLAP
# ----------------------------------------------------------------------

def values(df, col):
    if col is None:
        return None

    return set(
        df[col]
        .dropna()
        .astype(str)
        .str.strip()
    )

train_img = values(dfs["train"], image_cols["train"])
val_img = values(dfs["val"], image_cols["val"])
test_img = values(dfs["test"], image_cols["test"])

subtitle("TABLE 2D — CROSS-SPLIT IMAGE-ID OVERLAP")

image_overlap_rows = []

if all(v is not None for v in [train_img, val_img, test_img]):

    comparisons = [
        ("Train vs Validation", train_img, val_img),
        ("Train vs Test", train_img, test_img),
        ("Validation vs Test", val_img, test_img),
    ]

    for name, a, b in comparisons:

        overlap = a & b

        image_overlap_rows.append({
            "Comparison": name,
            "Overlapping image IDs": len(overlap),
            "Integrity status": "PASS" if len(overlap) == 0 else "FAIL",
        })

    print(pd.DataFrame(image_overlap_rows).to_string(index=False))

else:
    print("Image-ID overlap could not be completely evaluated.")

# ----------------------------------------------------------------------
# CROSS-SPLIT STUDY OVERLAP
# ----------------------------------------------------------------------

train_study = values(dfs["train"], study_cols["train"])
val_study = values(dfs["val"], study_cols["val"])
test_study = values(dfs["test"], study_cols["test"])

subtitle("TABLE 2E — CROSS-SPLIT STUDY-LEVEL OVERLAP")

study_overlap_rows = []

if all(v is not None for v in [train_study, val_study, test_study]):

    comparisons = [
        ("Train vs Validation", train_study, val_study),
        ("Train vs Test", train_study, test_study),
        ("Validation vs Test", val_study, test_study),
    ]

    for name, a, b in comparisons:

        overlap = a & b

        study_overlap_rows.append({
            "Comparison": name,
            "Overlapping studies": len(overlap),
            "Integrity status": "PASS" if len(overlap) == 0 else "FAIL",
        })

    print(pd.DataFrame(study_overlap_rows).to_string(index=False))

else:
    print("Study-level overlap could not be completely evaluated.")

# ----------------------------------------------------------------------
# CHECK SAME IMAGE ID WITH DIFFERENT STUDY
# ----------------------------------------------------------------------

subtitle("TABLE 2F — IMAGE-ID TO STUDY-ID CONSISTENCY")

combined_parts = []

for split in ["train", "val", "test"]:

    df = dfs[split]

    ic = image_cols[split]
    sc = study_cols[split]

    if ic and sc:

        temp = df[[ic, sc]].copy()
        temp.columns = ["image_id", "study_id"]
        temp["split"] = split

        combined_parts.append(temp)

if combined_parts:

    combined = pd.concat(
        combined_parts,
        ignore_index=True
    )

    mapping_counts = (
        combined
        .groupby("image_id")["study_id"]
        .nunique()
    )

    inconsistent = mapping_counts[
        mapping_counts > 1
    ]

    print("Image IDs mapped to more than one study:", len(inconsistent))

    if len(inconsistent) == 0:
        print("STATUS: PASS")
    else:
        print("STATUS: REVIEW REQUIRED")
        print(inconsistent.head(20).to_string())

else:
    print("Image/study mapping consistency could not be evaluated.")

# ----------------------------------------------------------------------
# EXACT FILE HASH DUPLICATES
# ----------------------------------------------------------------------

subtitle("TABLE 2G — EXACT IMAGE-CONTENT DUPLICATE AUDIT")

IMAGE_ROOTS = [
    ROOT / "data" / "images",
    ROOT / "images",
]

image_root = None

for candidate in IMAGE_ROOTS:
    if candidate.exists():
        image_root = candidate
        break

if image_root is None:

    print("Image directory not found.")
    print("Exact SHA-256 duplicate audit skipped.")

else:

    print("Image directory:")
    print(image_root)

    extensions = {
        ".png", ".jpg", ".jpeg",
        ".bmp", ".tif", ".tiff"
    }

    image_files = [
        p for p in image_root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in extensions
    ]

    print("Image files discovered:", len(image_files))

    def sha256(path):
        h = hashlib.sha256()

        with path.open("rb") as f:
            while True:
                block = f.read(1024 * 1024)

                if not block:
                    break

                h.update(block)

        return h.hexdigest()

    hash_to_files = {}

    for i, p in enumerate(image_files, start=1):

        digest = sha256(p)

        hash_to_files.setdefault(
            digest, []
        ).append(p)

        if i % 1000 == 0:
            print(f"Hashed {i}/{len(image_files)} images...")

    duplicate_groups = {
        h: paths
        for h, paths in hash_to_files.items()
        if len(paths) > 1
    }

    duplicate_files = sum(
        len(paths) - 1
        for paths in duplicate_groups.values()
    )

    print("\nExact duplicate hash groups:", len(duplicate_groups))
    print("Additional duplicate files:", duplicate_files)

    if len(duplicate_groups) == 0:
        print("STATUS: NO EXACT FILE DUPLICATES DETECTED")
    else:
        print("STATUS: DUPLICATES DETECTED — REVIEW REQUIRED")

        print("\nFirst duplicate groups:")

        for i, paths in enumerate(
            duplicate_groups.values(),
            start=1
        ):
            print(f"\nDuplicate group {i}")

            for p in paths:
                print(p)

            if i >= 10:
                break

# ----------------------------------------------------------------------
# PATIENT IDENTIFIER STATUS
# ----------------------------------------------------------------------

subtitle("TABLE 2H — PATIENT-LEVEL INDEPENDENCE STATUS")

patient_candidates = [
    "patient_id",
    "patientid",
    "patient",
    "subject_id",
    "subjectid",
]

found_patient_columns = {}

for split, df in dfs.items():

    pc = detect(
        df,
        patient_candidates
    )

    found_patient_columns[split] = pc

    print(
        f"{split.upper():10s}: "
        f"{pc if pc else 'NO PATIENT IDENTIFIER COLUMN'}"
    )

if all(
    found_patient_columns[s] is None
    for s in ["train", "val", "test"]
):

    print("\nPATIENT-LEVEL STATUS: NOT VERIFIABLE")
    print(
        "No genuine patient identifier was detected in the final "
        "internal split files."
    )
    print(
        "The research paper must explicitly state that patient-level "
        "independence could not be verified."
    )

# ----------------------------------------------------------------------
# FINAL AUDIT
# ----------------------------------------------------------------------

subtitle("TABLE 2I — FINAL SPLIT-INTEGRITY CONCLUSION")

image_pass = (
    all(
        row["Overlapping image IDs"] == 0
        for row in image_overlap_rows
    )
    if image_overlap_rows
    else False
)

study_pass = (
    all(
        row["Overlapping studies"] == 0
        for row in study_overlap_rows
    )
    if study_overlap_rows
    else False
)

print("Image-level split separation:", "PASS" if image_pass else "REVIEW")
print("Study-level split separation:", "PASS" if study_pass else "REVIEW")

if image_pass and study_pass:
    print("\nFINAL RESULT:")
    print("NO IMAGE-ID OR STUDY-ID CROSS-SPLIT LEAKAGE DETECTED.")
else:
    print("\nFINAL RESULT:")
    print("SPLIT INTEGRITY REQUIRES REVIEW.")

print(
    "\nIMPORTANT LIMITATION:"
)
print(
    "Patient-level independence is not established unless genuine "
    "patient identifiers are available."
)

title(
    "TABLE 2 EXTRACTION COMPLETE\n"
    "DATA LEAKAGE, SPLIT INTEGRITY AND DUPLICATE AUDIT"
)
