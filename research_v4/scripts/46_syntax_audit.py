from pathlib import Path
import py_compile

roots = [
    Path("research_v4/scripts"),
    Path("research_v4/caption")
]

passed = []
failed = []

for root in roots:

    for path in sorted(
        root.glob("*.py")
    ):

        try:

            py_compile.compile(
                str(path),
                doraise=True
            )

            passed.append(
                str(path)
            )

        except Exception as e:

            failed.append({
                "file": str(path),
                "error": str(e)
            })

print("=" * 80)
print("RESEARCH V4 PYTHON SYNTAX AUDIT")
print("=" * 80)

print("\nPassed:", len(passed))
print("Failed:", len(failed))

if failed:

    print("\nFAILED FILES")

    for item in failed:

        print("\n", item["file"])
        print(item["error"])

else:

    print(
        "\nALL RESEARCH V4 PYTHON FILES COMPILE SUCCESSFULLY"
    )

print("\nNo scripts were executed.")
print("No model training was started.")
