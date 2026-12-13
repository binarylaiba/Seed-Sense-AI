
from pathlib import Path
from collections import Counter

# Location of the downloaded dataset
DATASET_PATH = Path(
    r"C:\Users\nn\Downloads\canola_radiography_dataset-main\canola_radiography_dataset-main\dataset"
)

# Image formats we want to inspect
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

classes = ["ND", "LD", "MD", "HD"]

total_images = 0

print("CANOLA DATASET INSPECTION")
print("-" * 40)

for class_name in classes:
    folder = DATASET_PATH / class_name

    if not folder.exists():
        print(f"{class_name}: Folder not found!")
        continue

    images = [
        file for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    formats = Counter(file.suffix.lower() for file in images)

    print(f"\nClass: {class_name}")
    print(f"Total images: {len(images)}")
    print(f"Formats: {dict(formats)}")

    total_images += len(images)

print("\n" + "-" * 40)
print(f"TOTAL IMAGES: {total_images}")
