from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd
import re


REPORT_DIR = Path("data/reports")
OUTPUT_DIR = Path("processed")
OUTPUT_FILE = OUTPUT_DIR / "reports.csv"


def clean_text(text):
    if not text:
        return ""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_section(root, section_name):
    """
    Extract text from Open-I <AbstractText Label="..."> elements.
    """
    for elem in root.iter():
        if elem.tag.endswith("AbstractText"):
            label = elem.attrib.get("Label", "").upper()

            if label == section_name.upper():
                return clean_text(" ".join(elem.itertext()))

    return ""


def get_image_ids(root):
    """
    Extract image IDs referenced by the report.
    """
    image_ids = []

    for elem in root.iter():
        if elem.tag.endswith("parentImage"):
            image_id = elem.attrib.get("id")

            if image_id:
                image_ids.append(image_id)

    return image_ids


def get_mesh_terms(root):
    """
    Extract MeSH terms/labels when available.
    """
    terms = []

    for elem in root.iter():
        if elem.tag.endswith("automatic"):
            if elem.text:
                terms.append(clean_text(elem.text))

    return terms


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    xml_files = list(REPORT_DIR.rglob("*.xml"))

    print(f"Found {len(xml_files)} XML reports")

    rows = []

    for xml_file in xml_files:

        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()

            findings = get_section(root, "FINDINGS")
            impression = get_section(root, "IMPRESSION")

            # Following the paper: use findings + impression
            report = clean_text(f"{findings} {impression}")

            image_ids = get_image_ids(root)
            mesh_terms = get_mesh_terms(root)

            if not report:
                continue

            # One report can correspond to multiple X-rays
            if image_ids:
                for image_id in image_ids:
                    rows.append({
                        "report_file": xml_file.name,
                        "image_id": image_id,
                        "findings": findings,
                        "impression": impression,
                        "report": report,
                        "labels": " | ".join(mesh_terms)
                    })

            else:
                rows.append({
                    "report_file": xml_file.name,
                    "image_id": "",
                    "findings": findings,
                    "impression": impression,
                    "report": report,
                    "labels": " | ".join(mesh_terms)
                })

        except Exception as e:
            print(f"Error reading {xml_file}: {e}")

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    print()
    print("Finished!")
    print(f"Rows created: {len(df)}")
    print(f"Saved to: {OUTPUT_FILE}")

    if len(df) > 0:
        print()
        print("Example:")
        print(df.iloc[0])


if __name__ == "__main__":
    main()
    