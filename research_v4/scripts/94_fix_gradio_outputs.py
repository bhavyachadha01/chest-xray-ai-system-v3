from pathlib import Path
import re

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

labels = [
    ("status_output", "Frozen ResNet50 Assessment"),
    ("scores_output", "Possible Findings / Frozen ResNet50 Scores"),
    ("report_output", "R4 Guided Transformer Impression"),
    ("guidance_output", "General Guidance"),
    ("treatment_output", "General Medicine / Educational Symptom Guidance"),
    ("specialist_output", "Recommended Doctor / Specialist"),
]

for variable, label in labels:

    pattern = (
        rf'{variable}\s*=\s*gr\.Textbox\('
        rf'.*?'
        rf'\n\s*\)'
    )

    replacement = f'''{variable} = gr.Markdown(
        value="*Results will appear here after analysis.*",
        label="{label}"
    )'''

    s, count = re.subn(
        pattern,
        replacement,
        s,
        count=1,
        flags=re.DOTALL
    )

    if count != 1:
        raise RuntimeError(
            f"Could not replace {variable}"
        )

p.write_text(s, encoding="utf-8")

print("OUTPUT DISPLAY PATCH COMPLETE")
