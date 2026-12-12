from pathlib import Path
import re

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

labels = [
    ("status_output", "Frozen ResNet50 Assessment", 10),
    ("scores_output", "Possible Findings / Frozen ResNet50 Scores", 12),
    ("report_output", "R4 Guided Transformer Impression", 12),
    ("guidance_output", "General Guidance", 10),
    ("treatment_output", "General Medicine / Educational Symptom Guidance", 16),
    ("specialist_output", "Recommended Doctor / Specialist", 10),
]

for variable, label, lines in labels:

    pattern = (
        rf'{variable}\s*=\s*gr\.Markdown\('
        rf'.*?'
        rf'\n\s*\)'
    )

    replacement = f'''{variable} = gr.Textbox(
        label="{label}",
        lines={lines},
        interactive=False,
        show_copy_button=True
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
            f"Could not restore textbox: {variable}"
        )

p.write_text(s, encoding="utf-8")

print("RESULT BOXES RESTORED")
