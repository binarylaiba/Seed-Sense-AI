
from pathlib import Path
import shutil

DATASET_PATH = Path(
    r"C:\Users\nn\Downloads\canola_radiography_dataset-main\canola_radiography_dataset-main\dataset"
)

OUTPUT_PATH = Path("data/sample_images")

CLASSES = ["ND", "LD", "MD", "HD"]
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

SAMPLES_PER_CLASS = 5

for class_name in CLASSES:
    source_folder = DATASET_PATH / class_name
    destination_folder = OUTPUT_PATH / class_name

    destination_folder.mkdir(parents=True, exist_ok=True)

    images = sorted(
        file for file in source_folder.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image in images[:SAMPLES_PER_CLASS]:
        shutil.copy2(image, destination_folder / image.name)

    print(f"{class_name}: {min(len(images), SAMPLES_PER_CLASS)} samples copied")

print("\nSample preparation completed!")
