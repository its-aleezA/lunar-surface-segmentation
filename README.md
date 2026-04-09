# 🌑 Lunar Surface Segmentation

A classical image processing pipeline that segments lunar surface photographs into three distinct regions (**Sky**, **Large Rocks**, and **Small Rocks** and evaluates segmentation accuracy using the **Dice Coefficient** against provided ground truth masks.

> [!IMPORTANT]
> This project was built and tested on a sample lunar landscape dataset provided as part of a university open lab. The repository contains the source code, methodology, and output figures. Dataset is not included but the code will run on any folder of grayscale lunar images paired with colour ground truth masks.

**What it does**:
* ✅ **Noise-robust preprocessing**: Gaussian blur to handle lunar surface grain and lighting variation
* ✅ **Sky isolation via connectivity**: Otsu thresholding + connected component filtering to reliably extract the sky regardless of bright rock reflections
* ✅ **Rock classification by size**: Blob area analysis to distinguish large boulders from small scattered rocks
* ✅ **Per-class Dice evaluation**: Separate Dice Coefficient computed for Sky, Large Rocks, and Small Rocks against expert-labelled ground truth

---

## 📖 Overview

Lunar image analysis has real applications in robotic navigation, geological surveying, and mission planning. The challenge is that lunar surfaces are visually complex — inconsistent lighting, shadowing, and surface texture make it easy for naive thresholding to fail.

This pipeline takes a deliberate step-by-step approach using only classical DIP techniques. No deep learning, no external segmentation libraries. The sky is extracted first (it's always the brightest connected region touching the top of the frame), and the remaining region is then split into large and small rock classes purely by connected component area. Performance is measured class-by-class using the Dice Coefficient formula:

$$\text{Dice} = \frac{2 \cdot TP}{FN + 2 \cdot TP + FP}$$

Ground truth masks use a fixed colour convention: **Red = Sky**, **Blue = Large Rocks**, **Green = Small Rocks**.

---

## 📊 Data Source

The dataset used in this project were sourced from **Kaggle**. This includes individual lunar surface images and their corresponding ground truth masks.

- **Source**: [Artificial Lunar Rocky Landscape Dataset - Kaggle Dataset](https://www.kaggle.com/datasets/romainpessia/artificial-lunar-rocky-landscape-dataset)
- **Data Format**: PNG files

---

## 🚀 Quick Start

### 1. Prerequisites

```bash
pip install opencv-python numpy matplotlib
```

### 2. Folder Structure Expected

```text
images/
├── render/              # Input images
└── ground/              # Ground Truth colour masks
```

### 3. Run

```python
python lunar_segmentation.py
```

Results are printed to the console and intermediate step figures are displayed per image.

---

## 📊 Sample Output

| Image | Sky Dice | Large Rock Dice | Small Rock Dice | Mean Dice |
|-------|----------|-----------------|-----------------|-----------|
| lunar_01.png | 0.91 | 0.78 | 0.65 | 0.78 |
| lunar_02.png | 0.88 | 0.74 | 0.61 | 0.74 |

> Actual scores will vary by image. Small rocks are the hardest class, their small size means even a few misclassified pixels noticeably affect the Dice score.

---

## 🗂️ Project Structure

```text
├── images/
│   ├── render/              # Input images
│   └── ground/              # Ground Truth colour masks
├── lunar_segmentation.py    # Full pipeline
├── LICENSE                  # License
└── README.md
```

---

## 🔍 Methodology

The pipeline runs in four stages per image:

1. **Preprocessing**: A 5×5 Gaussian blur smooths out high-frequency noise from lunar surface grain without destroying the edges of rocks.

2. **Sky Segmentation**: A binary threshold isolates bright pixels. Connected component analysis then keeps only the blob that physically touches the top row of the image — this robustly handles cases where bright rocks pass the threshold but are clearly not sky.

3. **Rock Separation**: The non-sky region is passed through connected component analysis a second time. Each blob's pixel area is compared against a tunable threshold — blobs above it are classified as Large Rocks, blobs below as Small Rocks.

4. **Dice Evaluation**: Predicted binary masks for each class are compared pixel-by-pixel against the ground truth using the Dice Coefficient formula, giving a score between 0 (no overlap) and 1 (perfect match).

### Key tunable parameter

```python
area_threshold = 2000  # in pixels — adjust based on image resolution
```

If your images are higher resolution, large rocks will have more pixels — increase this value accordingly.

---

## 🖼️ Intermediate Visualisation

For every image the pipeline displays:

| Step | What you see |
|------|-------------|
| Original | Raw grayscale lunar photo |
| Sky Mask | Binary mask of detected sky |
| Large Rock Mask | Binary mask of large boulders |
| Small Rock Mask | Binary mask of small rocks |
| Predicted Mask | Final colour-coded segmentation |
| Ground Truth | Reference colour mask for comparison |

---

## 👤 Author

**[Aleeza Rizwan](https://github.com/its-aleezA)**

---

> [!NOTE]
> Built for academic purposes as part of a Digital Image Processing lab. The segmentation approach is intentionally classical — the goal was to understand the fundamentals of thresholding, morphology, and connected components rather than reach for a neural network.
