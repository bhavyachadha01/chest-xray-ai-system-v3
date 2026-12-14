def borderless_table(headers, rows):

    rows = [[str(x) for x in row] for row in rows]

    widths = []

    for i, header in enumerate(headers):

        width = len(str(header))

        for row in rows:
            width = max(width, len(row[i]))

        widths.append(width + 4)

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


rows = [
    [
        "Negative Case",
        "CXR1025_IM-0020-1001.png",
        "0 positive labels",
        "No disease confidently detected",
        "Pass"
    ],
    [
        "Strong Finding",
        "CXR1_1_IM-0001-3001.png",
        "Cardiomegaly: 77.01%",
        "Cardiomegaly detected",
        "Pass"
    ],
    [
        "Rare-Class Case",
        "CXR1021_IM-0017-1001-0001.png",
        "Pneumothorax: 2.44%",
        "Abstention / low support",
        "Pass"
    ]
]


print()
print("Table 17. Controlled Application Testing")
print()

borderless_table(
    [
        "Test Case",
        "Image",
        "Model Evidence",
        "Application Decision",
        "Status"
    ],
    rows
)

print()
print("Negative case: Dataset selected-positive count = 0.")
print("Strong case: Cardiomegaly threshold = 63.0%; score = 77.01%.")
print("Rare-class case: Dataset Pneumothorax label = 1; model score = 2.44%.")
print("Borderline and low-support predictions were not presented as confident disease detections.")
