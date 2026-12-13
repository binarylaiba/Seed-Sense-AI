
# SeedSense AI – Research and Dataset Documentation

## 1. Project Background

Mechanical damage can occur in seeds during harvesting, transportation, handling, and processing. This damage may affect seed quality, germination potential, and market value.

Traditional visual inspection mainly examines external appearance and may miss internal damage.

## 2. Why X-ray Imaging?

X-ray radiography allows researchers to examine the internal structure of seeds without cutting or destroying them.

It can help identify internal cracks and structural damage that may not be visible from the outside.

3D X-ray tomography can provide additional information about internal seed structures.

## 3. Dataset Information

Dataset name: Canola Radiography Dataset

Source:
https://github.com/divyanthlg/canola_radiography_dataset

Crop: Canola

Total images inspected: 3,029

Image format: BMP

### Class distribution

| Class | Meaning | Image Count |
|---|---|---:|
| ND | No Damage | 1,179 |
| LD | Low Damage | 672 |
| MD | Medium Damage | 814 |
| HD | High Damage | 364 |
| Total | | 3,029 |

## 4. Image Validation

All 3,029 images were checked using Python and the Pillow library.

- Valid images: 3,029
- Invalid images: 0
- Supported image format found: BMP

This confirms that all inspected files could be opened and verified.

## 5. Dataset Limitations

1. The dataset contains only canola seed images.
2. The four classes have unequal image counts.
3. All inspected images are in BMP format.
4. Image readability does not guarantee that every class label is scientifically correct.
5. The dataset alone does not establish how a model will perform on new images from different equipment or conditions.
6. No new machine-learning model has been trained or validated as part of this dataset inspection.

## 6. Relevance to SeedSense AI

The dataset can support a seed inspection workflow prototype.

The prototype can organize X-ray images, display their existing dataset categories, summarize batch records, and generate inspection reports.

The existing folder labels are dataset labels, not predictions made by our AI agents.

Any real-world damage assessment should be reviewed by a qualified human inspector unless a suitable model has been independently validated.

## 7. Research References

1. Nadimi, M., Loewen, G., & Paliwal, J. (2022).
Assessment of mechanical damage to flaxseeds using radiographic imaging and tomography.
Smart Agricultural Technology, 2, 100057.
https://doi.org/10.1016/j.atech.2022.100057

2. Nadimi, M., Divyanth, L. G., & Paliwal, J. (2023).
Automated detection of mechanical damage in flaxseeds using radiographic imaging and machine learning.
Food and Bioprocess Technology, 16, 526–536.
https://doi.org/10.1007/s11947-022-02939-5

3. Assessment of mechanical damage in canola using X-ray radiography and deep learning (2026).
https://www.sciencedirect.com/science/article/pii/S0168169926009488

## 8. Inspection Summary

A total of 3,029 canola X-ray images were inspected.

All four dataset categories were found, and all images passed file validation.

Twenty sample images (five per category) were copied into a separate demonstration folder.

A CSV manifest containing image filenames, classes, formats, dimensions, and image paths was generated.
