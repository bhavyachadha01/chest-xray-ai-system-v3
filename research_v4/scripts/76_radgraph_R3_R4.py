from pathlib import Path
import json
import pandas as pd
from radgraph import RadGraph

ROOT = Path(".")
CAP = ROOT / "research_v4/results/caption"
OUT = ROOT / "research_v4/results/clinical_caption"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "R3_Independent_Transformer":
        CAP / "densenet_transformer_seed42_ep5_val_predictions.csv",

    "R4_Guided_Transformer":
        CAP / "densenet_guided_transformer_seed42_ep5_val_predictions.csv"
}

rg = RadGraph()

def entity_stats(annotation):

    entities = annotation.get("entities", {})

    observations = 0
    present = 0
    absent = 0
    uncertain = 0
    anatomy = 0
    relations = 0

    for entity in entities.values():

        label = str(entity.get("label", ""))

        relations += len(
            entity.get("relations", [])
        )

        if label.startswith("Observation"):

            observations += 1

            if "definitely present" in label:
                present += 1

            elif "definitely absent" in label:
                absent += 1

            elif "uncertain" in label:
                uncertain += 1

        elif label.startswith("Anatomy"):

            anatomy += 1

    return {
        "observations": observations,
        "present_observations": present,
        "absent_observations": absent,
        "uncertain_observations": uncertain,
        "anatomy_entities": anatomy,
        "relations": relations
    }


all_rows = []
summaries = []

for model_name, path in MODELS.items():

    print("\n" + "=" * 80)
    print(model_name)
    print("=" * 80)

    df = pd.read_csv(path)

    if len(df) != 732:
        raise ValueError(
            f"{model_name}: expected 732 rows"
        )

    if df["image_id"].duplicated().any():
        raise ValueError(
            f"{model_name}: duplicate image IDs"
        )

    generated = (
        df["generated_impression"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    references = (
        df["actual_impression"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    # Process in small batches to keep CPU/RAM manageable.
    batch_size = 16

    generated_annotations = {}
    reference_annotations = {}

    for start in range(0, len(df), batch_size):

        end = min(
            start + batch_size,
            len(df)
        )

        print(
            f"Processing {start + 1}-{end}/{len(df)}",
            flush=True
        )

        gen_result = rg(
            generated[start:end]
        )

        ref_result = rg(
            references[start:end]
        )

        for local_index in range(end - start):

            global_index = start + local_index

            generated_annotations[
                global_index
            ] = gen_result[str(local_index)]

            reference_annotations[
                global_index
            ] = ref_result[str(local_index)]

    model_rows = []

    for i, row in df.iterrows():

        gen_stats = entity_stats(
            generated_annotations[i]
        )

        ref_stats = entity_stats(
            reference_annotations[i]
        )

        record = {
            "model": model_name,
            "image_id": row["image_id"],
            "report_file": row["report_file"],
            "generated_impression":
                row["generated_impression"],
            "actual_impression":
                row["actual_impression"]
        }

        for key, value in gen_stats.items():
            record[f"generated_{key}"] = value

        for key, value in ref_stats.items():
            record[f"reference_{key}"] = value

        model_rows.append(record)

    result = pd.DataFrame(model_rows)

    result.to_csv(
        OUT /
        f"{model_name}_radgraph_entities.csv",
        index=False
    )

    summary = {
        "model": model_name,
        "images": len(result)
    }

    for metric in [
        "observations",
        "present_observations",
        "absent_observations",
        "uncertain_observations",
        "anatomy_entities",
        "relations"
    ]:

        summary[
            f"mean_generated_{metric}"
        ] = result[
            f"generated_{metric}"
        ].mean()

        summary[
            f"mean_reference_{metric}"
        ] = result[
            f"reference_{metric}"
        ].mean()

    summaries.append(summary)

    all_rows.extend(model_rows)

summary_df = pd.DataFrame(
    summaries
)

summary_df.to_csv(
    OUT /
    "R3_R4_radgraph_summary.csv",
    index=False
)

pd.DataFrame(
    all_rows
).to_csv(
    OUT /
    "R3_R4_radgraph_all_entities.csv",
    index=False
)

print("\n" + "=" * 80)
print("RADGRAPH R3/R4 SUMMARY")
print("=" * 80)

print(
    summary_df.to_string(index=False)
)

print("\nSaved:")
print(OUT / "R3_R4_radgraph_summary.csv")

print("\nValidation captions only.")
print("Test set was NOT accessed.")
