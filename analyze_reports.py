import pandas as pd
import numpy as np
import re
from pathlib import Path


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

REPORTS_FILE = Path("processed/reports.csv")


# ---------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------

def tokenize(text):
    """
    Tokenize text using the same basic approach
    currently used for vocabulary creation.
    """
    return re.findall(r"[a-z0-9]+", str(text).lower())


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    print("=" * 60)
    print("RADIOLOGY REPORT LENGTH ANALYSIS")
    print("=" * 60)

    # Check that the CSV exists
    if not REPORTS_FILE.exists():
        print(f"\nERROR: Could not find: {REPORTS_FILE}")
        return

    print(f"\nReading: {REPORTS_FILE}")

    df = pd.read_csv(REPORTS_FILE)

    print(f"Total rows in CSV: {len(df)}")

    # Make sure report column exists
    if "report" not in df.columns:
        print("\nERROR: 'report' column was not found.")
        print("Available columns:")
        print(df.columns.tolist())
        return

    # Keep valid reports
    reports = df["report"].dropna().astype(str)

    reports = reports[
        reports.str.strip() != ""
    ]

    print(f"Valid reports: {len(reports)}")

    # Calculate report lengths in tokens
    lengths = reports.apply(
        lambda text: len(tokenize(text))
    )

    if len(lengths) == 0:
        print("\nERROR: No valid reports were found.")
        return

    print("\n" + "=" * 60)
    print("REPORT LENGTH STATISTICS (TOKENS)")
    print("=" * 60)

    print(f"Minimum:         {lengths.min()}")
    print(f"Average:         {lengths.mean():.2f}")
    print(f"Median:          {lengths.median():.2f}")
    print(f"90th percentile: {np.percentile(lengths, 90):.2f}")
    print(f"95th percentile: {np.percentile(lengths, 95):.2f}")
    print(f"99th percentile: {np.percentile(lengths, 99):.2f}")
    print(f"Maximum:         {lengths.max()}")

    print("\n" + "=" * 60)
    print("LONGEST REPORT")
    print("=" * 60)

    longest_index = lengths.idxmax()

    print(f"\nCSV row index: {longest_index}")
    print(f"Length: {lengths.loc[longest_index]} tokens")

    if "report_file" in df.columns:
        print(
            f"Report file: "
            f"{df.loc[longest_index, 'report_file']}"
        )

    if "image_id" in df.columns:
        print(
            f"Image ID: "
            f"{df.loc[longest_index, 'image_id']}"
        )

    print("\nReport text:")
    print("-" * 60)
    print(df.loc[longest_index, "report"])
    print("-" * 60)

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()