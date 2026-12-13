
import csv
from pathlib import Path

manifest = Path("data/dataset_manifest.csv")
output = Path("data/sample_batch.csv")

selected = {"ND": 0, "LD": 0, "MD": 0, "HD": 0}

with manifest.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    rows = []

    for record in reader:
        class_name = record["class"]

        if class_name in selected and selected[class_name] < 5:
            rows.append({
                "batch_id": "DEMO-BATCH-001",
                "filename": record["filename"],
                "class": class_name,
                "image_path": record["image_path"],
                "label_source": "Existing dataset folder label",
                "review_status": "Pending human review"
            })

            selected[class_name] += 1

with output.open("w", newline="", encoding="utf-8") as file:
    fields = [
        "batch_id", "filename", "class",
        "image_path", "label_source", "review_status"
    ]

    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("Sample batch created!")
print("Total sample records:", len(rows))
print("Class distribution:", selected)
