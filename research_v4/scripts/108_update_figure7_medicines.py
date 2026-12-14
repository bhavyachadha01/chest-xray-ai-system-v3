from pathlib import Path

p = Path(
    "research_v4/scripts/"
    "103_generate_figure7_controlled_examples.py"
)

s = p.read_text(encoding="utf-8-sig")

old = '''        compact_medicine = (
            "Educational information only: medication "
            "classes such as diuretics, ACE inhibitors/"
            "ARBs, or beta-blockers may be used for "
            "appropriate clinically confirmed cardiac "
            "conditions. No dosage is provided."
        )
'''

new = '''        compact_medicine = (
            "Educational medication information "
            "(after clinical confirmation):\\n"
            "- Diuretics\\n"
            "- ACE inhibitors / ARBs\\n"
            "- Beta-blockers\\n"
            "Selection depends on the confirmed underlying "
            "cardiac condition; no dosage is provided."
        )
'''

if old not in s:
    raise RuntimeError(
        "Cardiomegaly medicine display block not found."
    )

s = s.replace(old, new, 1)

p.write_text(s, encoding="utf-8")

print("FIGURE 7 MEDICINE DISPLAY UPDATED")
