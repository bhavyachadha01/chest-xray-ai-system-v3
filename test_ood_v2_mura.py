import os

from datasets import load_dataset
from src.chest_xray_ood_v2 import check_chest_xray_ood_v2


NUM_SAMPLES = 10

dataset = load_dataset(
    "MEDIFICS/MURADATASETSU",
    split="train",
    streaming=True
)

accepted = 0
rejected = 0

print("=" * 65)
print("OOD V2 - 10 MURA NON-CHEST TESTS")
print("=" * 65)

for index, sample in enumerate(dataset, start=1):

    temp_path = f"_temp_mura_{index}.png"

    try:
        sample["image"].convert("RGB").save(temp_path)

        result = check_chest_xray_ood_v2(
            temp_path
        )

        if result["accepted"]:
            accepted += 1
        else:
            rejected += 1

        print()
        print(f"SAMPLE {index}")
        print("ID:", sample.get("id"))
        print("STATUS:", result["status"])
        print(
            "LEFT LUNG:",
            f"{result['left_lung_area']:.4f}"
        )
        print(
            "RIGHT LUNG:",
            f"{result['right_lung_area']:.4f}"
        )
        print(
            "TOTAL LUNG:",
            f"{result['total_lung_area']:.4f}"
        )

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)

    if index >= NUM_SAMPLES:
        break


print()
print("=" * 65)
print("FINAL OOD TEST")
print("=" * 65)

print("Samples:", accepted + rejected)
print("Rejected:", rejected)
print("Incorrectly accepted:", accepted)

if accepted == 0:
    print("OOD NEGATIVE TEST: PASS")
else:
    print("OOD NEGATIVE TEST: CHECK REQUIRED")