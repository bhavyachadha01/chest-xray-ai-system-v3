from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

start = s.find("def create_status(results):")
end = s.find(
    "# ============================================================",
    start + len("def create_status(results):")
)

if start < 0 or end < 0:
    raise RuntimeError("create_status block not found")

new_status = '''def create_status(results):

    strong, borderline = split_display_findings(results)

    if not strong:

        return (
            "NO DISEASE CONFIDENTLY DETECTED\\n\\n"
            "None of the selected X-ray findings produced a "
            "strong model flag. Borderline outputs are not "
            "presented as detected disease.\\n\\n"
            "This does not prove that the chest X-ray is completely "
            "normal or exclude conditions outside the eight findings."
        )

    lines = [
        "MODEL-DETECTED FINDING(S)",
        ""
    ]

    for result in strong:

        lines.append(
            f"- {display_name(result['finding'])}"
        )

    lines.extend([
        "",
        "These are AI model findings and require "
        "professional confirmation."
    ])

    return "\\n".join(lines)


'''

s = s[:start] + new_status + s[end:]

p.write_text(s, encoding="utf-8")

print("DISEASE/FINDING DISPLAY UPDATED")
