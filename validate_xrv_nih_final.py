from pathlib import Path
import csv
import time
import traceback

from src.predict_xrv_findings import format_xrv_findings


ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "data" / "images"

OUTPUT_DIR = (
    ROOT
    / "research_v4"
    / "results"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "xrv_nih_pipeline_validation.csv"
)

VALID_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
}

MAX_IMAGES = 1000


def get_images():

    images = [
        path
        for path in IMAGE_DIR.rglob("*")
        if (
            path.is_file()
            and
            path.suffix.lower()
            in VALID_EXTENSIONS
        )
    ]

    return sorted(images)


def main():

    images = get_images()

    print("=" * 70)
    print("NIH / XRV PIPELINE VALIDATION")
    print("=" * 70)

    print(
        "Images found:",
        len(images)
    )

    if not images:

        raise RuntimeError(
            f"No images found in {IMAGE_DIR}"
        )

    images = images[
        :MAX_IMAGES
    ]

    print(
        "Images selected:",
        len(images)
    )

    print(
        "Output:",
        OUTPUT_CSV
    )

    print()

    success = 0
    failed = 0

    start_time = time.time()

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            "index",
            "image",
            "status",
            "output",
            "error",
        ])

        for index, image_path in enumerate(
            images,
            start=1
        ):

            try:

                output = format_xrv_findings(
                    str(image_path),
                    top_n=8
                )

                success += 1

                writer.writerow([
                    index,
                    str(
                        image_path.relative_to(
                            ROOT
                        )
                    ),
                    "success",
                    str(output),
                    "",
                ])

            except Exception as error:

                failed += 1

                writer.writerow([
                    index,
                    str(
                        image_path.relative_to(
                            ROOT
                        )
                    ),
                    "failed",
                    "",
                    (
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
                ])

                print()
                print(
                    "ERROR:",
                    image_path.name
                )

                traceback.print_exc()

            if index % 25 == 0:

                elapsed = (
                    time.time()
                    - start_time
                )

                print(
                    f"Processed: "
                    f"{index}/"
                    f"{len(images)} "
                    f"| success={success} "
                    f"| failed={failed} "
                    f"| elapsed="
                    f"{elapsed / 60:.1f} min",
                    flush=True
                )

                file.flush()

    elapsed = (
        time.time()
        - start_time
    )

    print()
    print("=" * 70)
    print("VALIDATION COMPLETE")
    print("=" * 70)

    print(
        "Processed:",
        len(images)
    )

    print(
        "Successful:",
        success
    )

    print(
        "Failed:",
        failed
    )

    print(
        "Success rate:",
        f"{success / len(images) * 100:.2f}%"
    )

    print(
        "Total time:",
        f"{elapsed / 60:.1f} minutes"
    )

    print(
        "Results:",
        OUTPUT_CSV
    )


if __name__ == "__main__":
    main()