from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
import pandas as pd

OUTPUT = Path("research_v4/results")

files = list(
    Path("data/reports").rglob("*.xml")
)

tag_counts = Counter()
attribute_counts = Counter()
candidate_counts = Counter()
errors = 0

for path in files:

    try:
        root = ET.parse(path).getroot()

        tags = set()
        attributes = set()
        candidates = set()

        for element in root.iter():

            tag = element.tag.split("}")[-1]

            tags.add(tag)

            for attribute in element.attrib:
                attributes.add(f"{tag}:{attribute}")

            if any(
                word in tag.lower()
                for word in [
                    "patient",
                    "subject",
                    "person"
                ]
            ):
                candidates.add(tag)

            for attribute in element.attrib:

                if any(
                    word in attribute.lower()
                    for word in ["patient", "subject", "person"]
                ):
                    candidates.add(f"{tag}:{attribute}")

        tag_counts.update(tags)
        attribute_counts.update(attributes)
        candidate_counts.update(candidates)

    except ET.ParseError:
        errors += 1

pd.DataFrame(
    tag_counts.most_common(),
    columns=["xml_tag", "report_count"]
).to_csv(
    OUTPUT / "xml_tag_inventory.csv",
    index=False
)

pd.DataFrame(
    attribute_counts.most_common(),
    columns=["xml_attribute", "report_count"]
).to_csv(
    OUTPUT / "xml_attribute_inventory.csv",
    index=False
)

pd.DataFrame(
    candidate_counts.most_common(),
    columns=["candidate_identifier_field", "report_count"]
).to_csv(
    OUTPUT / "patient_metadata_candidates.csv",
    index=False
)

print("XML files:", len(files))
print("Parse errors:", errors)

print("\nPOTENTIAL PATIENT IDENTIFIER FIELDS")

for name, count in candidate_counts.most_common():
    print(name, count)

if not candidate_counts:
    print("No obvious patient identifier fields found.")

print("\nStudy IDs must not be assumed to be patient IDs.")
print("Identifier semantics require dataset documentation.")
print("\nPARALLEL TASK 3 COMPLETE")
