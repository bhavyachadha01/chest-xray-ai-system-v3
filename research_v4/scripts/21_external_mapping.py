from pathlib import Path
import pandas as pd

output = Path("research_v4/external")
output.mkdir(parents=True, exist_ok=True)

mapping = [
    ["atelectasis", "Atelectasis", "candidate_match"],
    ["cardiomegaly", "Cardiomegaly", "candidate_match"],
    ["emphysema", "Emphysema", "candidate_match"],
    ["opacity", "", "no_direct_equivalent"],
    ["pneumothorax", "Pneumothorax", "candidate_match"],
    ["pleural_effusion", "Effusion", "candidate_match"],
    ["nodule", "Nodule", "candidate_match"],
    ["scarring", "", "no_direct_equivalent"]
]

df = pd.DataFrame(
    mapping,
    columns=["our_class", "NIH_label", "status"]
)

df.to_csv(output / "nih_label_mapping.csv", index=False)

print(df.to_string(index=False))
print("\nCandidate compatible classes: 6")
print("Label definitions require verification.")
print("PARALLEL TASK 10 COMPLETE")
