
from pathlib import Path
from PIL import Image
import csv

DATASET_PATH = Path(
    r"C:\Users\nn\Downloads\canola_radiography_dataset-main\canola_radiography_dataset-main\dataset"
)

OUTPUT_FILE = Path("data/dataset_manifest.csv")

CLASSES = ["ND", "LD", "MD", "HD"]
EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

rows = []

for class_name in CLASSES:
    folder = DATASET_PATH / class_name

    for file in sorted(folder.rglob("*")):
        if file.is_file() and file.suffix.lower() in EXTENSIONS:
            try:
                with Image.open(file) as img:
                    width, height = img.size

                rows.append({
                    "filename": file.name,
                    "class": class_name,
                    "format": file.suffix.lower(),
                    "width": width,
                    "height": height,
                    "image_path": str(file)
                })

            except Exception as error:
                print(f"Could not read {file.name}: {error}")

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as csvfile:
    fieldnames = [
        "filename", "class", "format",
        "width", "height", "image_path"
    ]

    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Manifest created: {OUTPUT_FILE}")
print(f"Total records: {len(rows)}")
