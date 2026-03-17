# DocFusion: Intelligent Document Processing Pipeline

## Overview

This project implements an **end-to-end machine learning pipeline** for processing scanned business documents such as receipts and invoices.

The system automatically:

1. Understands scanned documents
2. Extracts structured fields
3. Detects suspicious or forged documents

The pipeline is designed to work in **real-world noisy environments**, handling OCR errors, layout variations, and document manipulation attempts.

This solution was developed for the **2026 ML Rihal CodeStacker Challenge – DocFusion**.

---
## Pipeline Highlights

The DocFusion system was designed with production constraints in mind.

Key design principles:

- **Robust OCR processing** for noisy document images
- **Rule-based extraction with fallback mechanisms**
- **Lightweight anomaly detection model**
- **Efficient inference pipeline compatible with automated evaluation**

The pipeline prioritizes **speed, reliability, and deterministic behavior**, ensuring it runs smoothly within the DocFusion Autograder Harness environment.

## Project Structure

```text
my_submission/
├── solution.py
├── app.py
├── README.md
├── Dockerfile
├── src/
│   ├── __init__.py
│   ├── ocr_utils.py
│   └── field_extractor.py
└── notebooks/
```

## Dependencies

Main dependencies:

- opencv-python
- pytesseract
- Pillow
- numpy
- streamlit
- PyMuPDF

## Notes on Evaluation
The provided `dummy_data` includes structured `fields` for local smoke testing.
However, the pipeline also includes an OCR fallback mechanism so that it can operate when structured fields are missing in the private evaluation environment.

## Current Limitations
- OCR quality depends on scan clarity
- Fraud detection on very small datasets may be unstable
- The current baseline uses lightweight features for speed and compatibility
## System Architecture

```text
Document Image
│
▼
Image Processing + OCR
│
▼
Field Extraction
(vendor, date, total)
│
▼
Feature Engineering
(statistical + visual)
│
▼
Fraud Detection Model
(Logistic Regression)
│
▼
Final Prediction
```

## Key Components

## 1. OCR Engine

The system uses **Tesseract OCR** through `pytesseract` to extract text from document images.

Image preprocessing includes:

- grayscale conversion
- gaussian smoothing
- adaptive thresholding

This improves OCR performance on noisy scanned documents.

---

# 2. Field Extraction

From the OCR text we extract three structured fields:
1. Vendor
2. Date
3. Total
Extraction logic includes:

### Vendor Detection

The vendor is estimated from the **top region of the receipt** using heuristics:

- prioritize alphabetic lines
- penalize digits
- ignore invoice keywords

### Date Detection

Multiple regex patterns detect formats like:
YYYY-MM-DD
DD-MM-YYYY
YYYY/MM/DD

Dates are normalized into:
YYYY-MM-DD

### Total Detection

The system searches for keywords such as:
total
grand total
amount due
balance due

If no strong total keyword is found, the system falls back to likely numeric candidates from the lower region of the document.

---

# 3. Feature Engineering

Two types of features are used.

## Statistical Features

Robust statistics help detect unusual amounts:

- log(total)
- global robust z-score
- vendor-specific z-score
- missing field indicators

Robust statistics use:
Median
MAD (Median Absolute Deviation)

This avoids sensitivity to outliers.

---

# 4. Visual Document Features

The system extracts visual features from the document image:

- aspect ratio
- edge density
- Laplacian variance (texture)
- ink density
- bottom-region edge ratio

These features help detect:
layout manipulation
copy-paste edits
visual anomalies

---

# 5. Copy-Move Forgery Detection

The bottom section of the document is analyzed using **ORB feature matching**.

This helps detect:

- duplicated patches
- copy-paste tampering
- altered totals

The ORB self-match score is used as a forgery signal.

---

# 6. Fraud Detection Model

A lightweight **Logistic Regression classifier** is trained using:
SGD optimization
L2 regularization

Advantages:

- very fast
- memory efficient
- suitable for evaluation harness constraints

---

# Threshold Calibration

Instead of using a fixed threshold, the system performs:
K-fold cross-validation

to find the optimal classification threshold that balances:
F1 score
Accuracy

The final threshold is stored with the trained model.

---

# Prediction Output Format

Predictions follow the required `JSONL` format.

### Example

```json
{"id":"t001","vendor":"ACME Corp","date":"2024-04-27","total":"20.89","is_forged":0}
```

Required fields:

- id
- is_forged

Optional fields:

- vendor
- date
- total

---

# Running the Project

## 1. Activate Environment

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 2. Run Local Validation

```bash
python check_submission.py \
  --submission ./my_submission \
  --data ./dummy_data
```

Expected Output:

```
[check] PASSED
test records: 10
predictions: 10
```

The pipeline is robust to missing metadata.

If the document fields are not present in the input JSON:

vendor
date
total

the system automatically extracts them using OCR.

## Performance Considerations

The solution is optimized for:

fast inference
low memory usage
small model size

This ensures compatibility with the automated evaluation harness.

## Reproducibility

This project was designed to ensure deterministic and reproducible execution.

Key reproducibility guarantees:

- Fixed model training pipeline
- Deterministic preprocessing steps
- Explicit dependency management
- Docker containerization for consistent runtime environments

The system produces identical outputs when run on the same input dataset.

## Processing Pipeline

The DocFusion pipeline consists of four main stages:

1. **OCR Extraction**  
   Extract raw text from scanned receipts and invoices.

2. **Field Extraction**  
   Identify key structured fields such as vendor, date, and total.

3. **Anomaly Detection**  
   Combine statistical and visual signals to estimate forgery likelihood.

4. **Visualization & Explanation**  
   Display suspicious regions, heatmaps, and a human-readable summary through the dashboard.

## Demo Screenshots

### Main Dashboard
Interactive interface where users upload documents and inspect extraction and anomaly results.
<p align="center">
<img src="docs/dashboard_main.png" width="900">
</p>

### Suspicious Region Annotation

<p align="center">
<img src="docs/dashboard_annotated_v2.png" width="900">
</p>

### Forgery Heatmap
<p align="center">
<img src="docs/dashboard_heatmap_v1.png" width="900">
</p>

<p align="center">
<img src="docs/dashboard_heatmap.png" width="900">
</p>

# Docker Deployment

Build the Docker image:

```bash
docker build -t docfusion -f my_submission/Dockerfile .
```

Run the container:

```bash
docker run -p 8510:8510 docfusion
```

Then open:

```
http://localhost:8510
```

# Harness Integration

The system implements the required evaluation interface:

```python
class DocFusionSolution:

    def train(self, train_dir, work_dir):
        ...

    def predict(self, model_dir, data_dir, out_path):
        ...
```
## Future Improvements
Possible enhancements include:

• Advanced Layout Understanding: Integrating layout-aware document models (e.g., LayoutLM) to improve structured field extraction from complex document layouts.

• Enhanced Integrity Verification: Extending tampering detection using stronger visual consistency checks and vendor behavior analysis.

---
## Challenge Compliance

This solution satisfies the key requirements of the **DocFusion Challenge**:

✔ Structured field extraction (vendor, date, total)  
✔ Forgery detection (`is_forged`)  
✔ JSONL output compatible with the Autograder Harness  
✔ Web dashboard for visual inspection  
✔ Docker containerized deployment  
✔ Python 3.13 compatible environment  

## Supported Inputs

The pipeline supports both:

- scanned images (`.png`, `.jpg`, `.jpeg`, `.webp`)
- scanned PDFs (`.pdf`)

For PDFs, the first page is rasterized before OCR and visual feature extraction.

The project is structured to run seamlessly within the official evaluation pipeline.

## Author

**Jihan Alnofli**  
Machine Learning Developer  

Project: **DocFusion – Intelligent Document Processing Pipeline**  
Developed for **Rihal CodeStacker Challenge 2026**

## Reproducibility

The project can be reproduced using:

- **Docker (recommended)**
- **Python 3.13 environment with requirements.txt**

All experiments and preprocessing steps are deterministic to ensure consistent results across runs.

## Local Validation Result

The submission was validated successfully using the provided local checker:

```bash
python check_submission.py --submission ./my_submission --data ./dummy_data

[check] PASSED
test records: 10
predictions: 10