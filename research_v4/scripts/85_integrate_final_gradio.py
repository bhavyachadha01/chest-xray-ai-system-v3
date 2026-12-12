from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

start = s.find("def analyze_xray(image_path):")

end_marker = "# ============================================================\n# GRADIO APPLICATION"
end = s.find(end_marker, start)

if start < 0 or end < 0:
    raise RuntimeError(
        "analyze_xray block not found."
    )

new_function = r'''def analyze_xray(image_path):

    if not image_path:

        return (
            "Please upload or paste a chest X-ray.",
            "",
            "",
            "",
            "",
            ""
        )

    # ========================================================
    # FINAL FROZEN RESNET50 CLASSIFIER
    # ========================================================

    try:

        results = predict_diseases(
            image_path
        )

    except Exception as error:

        return (
            "CLASSIFIER ERROR",
            str(error),
            "",
            "",
            "",
            ""
        )

    if not results:

        return (
            "CLASSIFIER ERROR",
            "No model predictions were returned.",
            "",
            "",
            "",
            ""
        )

    # ========================================================
    # BUILD R4 GUIDANCE
    # Fixed class order required by the Guided Transformer.
    # ========================================================

    class_order = [
        "atelectasis",
        "cardiomegaly",
        "emphysema",
        "opacity",
        "pneumothorax",
        "pleural_effusion",
        "nodule",
        "scarring"
    ]

    by_name = {
        result["finding"]: result
        for result in results
    }

    try:

        finding_scores = [
            float(
                by_name[disease]["probability"]
            )
            for disease in class_order
        ]

        finding_support = [
            int(
                by_name[disease]["above_threshold"]
                and
                not by_name[disease]["low_support"]
            )
            for disease in class_order
        ]

    except Exception as error:

        return (
            "GUIDANCE ERROR",
            str(error),
            "",
            create_guidance(results),
            create_treatment(results),
            create_specialist(results)
        )

    # ========================================================
    # FROZEN R4 GUIDED TRANSFORMER
    # ========================================================

    try:

        generated_report = (
            generate_guided_report(
                image_path,
                finding_scores,
                finding_support,
                threads=2
            )
        )

    except Exception as error:

        generated_report = (
            "R4 REPORT GENERATION ERROR\n\n"
            + str(error)
        )

    # Do not silently clean <unk>, repetition, or other
    # generation failures. They are genuine model behaviour.

    if not str(generated_report).strip():

        generated_report = (
            "[The frozen R4 model generated "
            "an empty impression.]"
        )

    report_text = (
        str(generated_report)
        + "\n\n"
        + "Research prototype output. "
        + "This generated impression is not a diagnosis "
        + "and requires qualified professional review."
    )

    return (
        create_status(results),
        create_scores(results),
        report_text,
        create_guidance(results),
        create_treatment(results),
        create_specialist(results)
    )


'''

s = s[:start] + new_function + s[end:]

p.write_text(
    s,
    encoding="utf-8"
)

print("Final R4 pipeline connected to app.py")
