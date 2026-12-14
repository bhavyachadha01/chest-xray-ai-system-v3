from pathlib import Path

p = Path(
    "research_v4/scripts/"
    "110_R3_R4_false_normal_mcnemar.py"
)

s = p.read_text(encoding="utf-8-sig")

start = s.find(
    "# ------------------------------------------------------------\n"
    "# CHEXBERT POSITIVE INTERPRETATION"
)

end = s.find(
    "# ------------------------------------------------------------\n"
    "# PAIRED 2x2 TABLE",
    start
)

if start < 0 or end < 0:
    raise RuntimeError(
        "Could not locate false-normal reconstruction section."
    )

replacement = r'''# ------------------------------------------------------------
# ORIGINAL CHEXBERT FALSE-NORMAL DEFINITION
# ------------------------------------------------------------
#
# Reproduces the definition used in:
# research_v4/scripts/78_chexbert_R3_R4_comparison.py
#
# False-normal proxy:
# generated No Finding = positive
# AND
# reference No Finding != positive
#
# This is an automated CheXbert proxy, not radiologist
# adjudication.
# ------------------------------------------------------------

ref_no_finding = (
    pd.to_numeric(
        ref[NO_FINDING],
        errors="coerce"
    ).to_numpy(dtype=float)
    == 1
)

r3_no_finding = (
    pd.to_numeric(
        r3[NO_FINDING],
        errors="coerce"
    ).to_numpy(dtype=float)
    == 1
)

r4_no_finding = (
    pd.to_numeric(
        r4[NO_FINDING],
        errors="coerce"
    ).to_numpy(dtype=float)
    == 1
)

r3_false_normal = (
    r3_no_finding
    &
    (~ref_no_finding)
)

r4_false_normal = (
    r4_no_finding
    &
    (~ref_no_finding)
)

print()
print("Reconstructed using ORIGINAL project definition:")

print(
    "Reference No Finding:",
    int(ref_no_finding.sum())
)

print(
    "R3 generated No Finding:",
    int(r3_no_finding.sum())
)

print(
    "R4 generated No Finding:",
    int(r4_no_finding.sum())
)

print(
    "R3 false-normal:",
    int(r3_false_normal.sum())
)

print(
    "R4 false-normal:",
    int(r4_false_normal.sum())
)

# ------------------------------------------------------------
# AUTHORITATIVE SAFETY CHECKS
# ------------------------------------------------------------

if int(ref_no_finding.sum()) != 492:
    raise ValueError(
        "Reference No Finding count does not reproduce 492."
    )

if int(r3_no_finding.sum()) != 689:
    raise ValueError(
        "R3 generated No Finding count does not reproduce 689."
    )

if int(r4_no_finding.sum()) != 566:
    raise ValueError(
        "R4 generated No Finding count does not reproduce 566."
    )

if int(r3_false_normal.sum()) != 211:
    raise ValueError(
        "R3 false-normal count does not reproduce 211."
    )

if int(r4_false_normal.sum()) != 133:
    raise ValueError(
        "R4 false-normal count does not reproduce 133."
    )

'''

s = (
    s[:start]
    + replacement
    + s[end:]
)

# The old case-level audit referred to the previous
# reconstruction variable. Replace it with the correct one.

s = s.replace(
    '"reference_has_positive_finding": reference_has_positive,',
    '"reference_no_finding": ref_no_finding,'
)

p.write_text(
    s,
    encoding="utf-8"
)

print(
    "SCRIPT 110 PATCHED TO ORIGINAL CHEXBERT DEFINITION"
)
