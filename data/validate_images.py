
from pathlib import Path
from PIL import Image

DATASET_PATH = Path(
    r"C:\Users\nn\Downloads\canola_radiography_dataset-main\canola_radiography_dataset-main\dataset"
)

CLASSES = ["ND", "LD", "MD", "HD"]

valid_images = 0
invalid_images = 0

print("IMAGE VALIDATION REPORT")
print("-" * 40)

for class_name in CLASSES:
    folder = DATASET_PATH / class_name
    class_valid = 0
    class_invalid = 0

    for file in folder.rglob("*"):
        if file.is_file() and file.suffix.lower() == ".bmp":
            try:
                with Image.open(file) as img:
                    img.verify()
                class_valid += 1
            except Exception:
                class_invalid += 1

    valid_images += class_valid
    invalid_images += class_invalid

    print(f"{class_name}: Valid={class_valid}, Invalid={class_invalid}")

print("-" * 40)
print(f"Total valid: {valid_images}")
print(f"Total invalid: {invalid_images}")
