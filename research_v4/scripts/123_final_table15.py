import pandas as pd

def borderless_table(headers, rows):

    rows = [[str(x) for x in row] for row in rows]

    widths = []

    for i, header in enumerate(headers):

        width = len(str(header))

        for row in rows:
            width = max(width, len(row[i]))

        widths.append(width + 5)

    print(
        "".join(
            str(headers[i]).center(widths[i])
            for i in range(len(headers))
        )
    )

    for row in rows:
        print(
            "".join(
                row[i].center(widths[i])
                for i in range(len(headers))
            )
        )


internal_auroc = 0.708146
internal_ap = 0.255281

external_auroc = 0.616835
external_ap = 0.139527

auroc_change = external_auroc - internal_auroc
ap_change = external_ap - internal_ap

auroc_relative = (
    (external_auroc - internal_auroc)
    / internal_auroc
) * 100

ap_relative = (
    (external_ap - internal_ap)
    / internal_ap
) * 100


print()
print("Table 15. Internal-to-External Generalization Performance")
print()

borderless_table(
    [
        "Evaluation",
        "Population",
        "Macro AUROC",
        "Macro AP"
    ],
    [
        [
            "Internal Test",
            "388 images / 203 studies",
            f"{internal_auroc:.4f}",
            f"{internal_ap:.4f}"
        ],
        [
            "NIH External",
            "25,596 images / 2,797 patients",
            f"{external_auroc:.4f}",
            f"{external_ap:.4f}"
        ]
    ]
)


print()
print("Table 15B. Internal-to-External Performance Change")
print()

borderless_table(
    [
        "Metric",
        "Internal",
        "External",
        "Absolute Change",
        "Relative Change"
    ],
    [
        [
            "Macro AUROC",
            f"{internal_auroc:.4f}",
            f"{external_auroc:.4f}",
            f"{auroc_change:.4f}",
            f"{auroc_relative:.2f}%"
        ],
        [
            "Macro AP",
            f"{internal_ap:.4f}",
            f"{external_ap:.4f}",
            f"{ap_change:.4f}",
            f"{ap_relative:.2f}%"
        ]
    ]
)


print()
print("Internal evaluation: Frozen internal test set")
print("External evaluation: NIH ChestX-ray14")
print("NIH training or fine-tuning: No")
print("NIH threshold optimization: No")
print("NIH-based model selection: No")
