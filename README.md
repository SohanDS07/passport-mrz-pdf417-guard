# passport-pdf417-guard

**Mask PDF417 barcodes out of real-world passport images before document aligners or MRZ detectors lock onto them.**

`20 MB ONNX` · `CPU-only` · `Zero PyTorch at inference`

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1f6feb?style=flat-square&logo=python&logoColor=white)](#3-quick-start)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-0969da?style=flat-square&logo=onnx&logoColor=white)](#2-how-model-1-passport-pdf417-guard-works)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](#3-quick-start)
[![YOLOX-Tiny](https://img.shields.io/badge/Model-YOLOX--Tiny-2da44e?style=flat-square)](#model-specs)
[![YOLOX-MRZ Demo](https://img.shields.io/badge/Live%20Demo-YOLOX--MRZ-8957e5?style=flat-square&logo=fastapi&logoColor=white)](https://your-demo-link.example.com)
[![CI](https://github.com/SohanDS07/Pdf417-and-MRZ-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/SohanDS07/Pdf417-and-MRZ-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-6e7781?style=flat-square)](LICENSE)

---

## Why We Built This

In clean benchmark datasets, off-the-shelf document aligners and MRZ detectors (`DocAligner`, `MRZScanner`, and similar OCR pipelines) work reliably.

In **real-world production**, however, many passports carry a dense **PDF417 2D barcode** on the data or back page. Under mobile camera glare, skew, or compression, those high-contrast barcode rows look like text lines—causing document aligners and MRZ detectors to falsely lock onto the barcode instead of the Machine Readable Zone (MRZ), or corrupt the alignment crop.

We built this repository to solve that production failure with two complementary approaches:
- **Model 1 (`passport-pdf417-guard`)**: An open-source, CPU-only ONNX preprocessing guard that detects and masks PDF417 barcodes before downstream aligners/OCR run.
- **Model 2 (`YOLOX-MRZ`)**: Our direct MRZ-line detector that locates `MRZ_line_1`, `MRZ_line_2`, and `MRZ_line_3` in a single pass—ignoring barcodes, stamps, holograms, and glare altogether.

---

## Architecture Overview

```mermaid
flowchart TB
    Input["Raw / Aligned Passport Image (BGR)"]

    subgraph M1["Model 1: PDF417 Guard (Open-Source Preprocessing)"]
        direction LR
        M1A["Letterbox 640x640 (pad=114)"] --> M1B["YOLOX-Tiny ONNX<br/>(pdf417_yolox_tiny.onnx)"]
        M1B --> M1C{"PDF417 Detected?<br/>(conf > 0.80, NMS 0.45)"}
        M1C -- Yes --> M1D["Mask Box + 6px Pad (White)"]
        M1C -- No --> M1E["Pass Through Unchanged"]
        M1D --> M1F["Downstream Aligners & OCR<br/>(DocAligner / MRZScanner)"]
        M1E --> M1F
    end

    subgraph M2["Model 2: YOLOX-MRZ (Direct Detection - Recommended)"]
        direction LR
        M2A["Letterbox 640x640"] --> M2B["YOLOX-Tiny PyTorch<br/>(Direct MRZ Detector)"]
        M2B --> M2C["Detect MRZ_line_1 / 2 / 3<br/>(conf > 0.20, NMS 0.45)"]
        M2C --> M2D["Merge Lines + Aspect Guard (6.2) + 3% Pad"]
        M2D --> M2E["MRZ Recognition Model"]
    end

    Input --> M1A
    Input --> M2A
    M1F --> Out["Extracted MRZ Text"]
    M2E --> Out
```

---

## Index & Overview

| Solution | Role | Accuracy | Status & Link |
| :--- | :--- | :--- | :--- |
| **Model 1: `passport-pdf417-guard`** | Detects & masks PDF417 barcodes before OCR | High (fixes barcode interference) | Open-source (weights + code included) · [Model 1 Details](#1-the-pdf417-problem) |
| **Model 2: `YOLOX-MRZ` (Recommended)** | Detects MRZ lines directly in one pass | **Best** (immune to barcodes, stamps, glare) | Confidential (production weights not pushed) · [Model 2 Details](#4-model-2-direct-mrz-line-detection-yolox-mrz) · [Test Live Model](https://your-demo-link.example.com) |

> [!NOTE]
> We cannot push the `YOLOX-MRZ` (Model 2) weights to this repository because the model is confidential and active in our production product. However, you can test the model directly via the live demo URL above.

---

## 1. The PDF417 Problem

In clean benchmark datasets, off-the-shelf document aligners and MRZ detectors (`DocAligner`, `MRZScanner`, and similar OCR pipelines) perform well.

In **real-world production**, many passports carry a dense **PDF417 2D barcode** on the data or back page. Under mobile camera glare, skew, or compression, those high-contrast barcode rows resemble text lines. As a result, document and MRZ detectors frequently lock onto the PDF417 barcode instead of the Machine Readable Zone (MRZ), or corrupt the alignment crop.

**Model 1 (`passport-pdf417-guard`)** solves this as a lightweight preprocessing guard: it detects the PDF417 region with a fine-tuned YOLOX-Tiny ONNX model and masks it out before downstream OCR runs.

---

## 2. How Model 1 (`passport-pdf417-guard`) Works

```mermaid
flowchart LR
    A["Raw / Aligned Passport Image (BGR)"] --> B["Letterbox 640x640 (pad=114)"]
    B --> C["YOLOX-Tiny ONNX (strides 8, 16, 32)"]
    C --> D{"PDF417 Detected?\n(conf > 0.80, NMS 0.45)"}
    D -- Yes --> E["Fill Box + 6px Pad (White)"]
    D -- No --> F["Pass Through Unchanged"]
    E --> G["Clean Image -> DocAligner / MRZScanner / OCR"]
    F --> G
```

### Model Specs

| Property | Value |
| :--- | :--- |
| **Architecture** | YOLOX-Tiny (`depth=0.33`, `width=0.375`) |
| **Input** | `640 x 640` BGR, letterbox padded (`114`), NCHW `float32` |
| **Classes** | `1` (`PDF417`) |
| **Default Thresholds** | `conf = 0.80`, `nms_iou = 0.45`, `mask_pad = 6 px` |
| **Runtime** | `onnxruntime` (CPU), no PyTorch or YOLOX package required |
| **Artifact** | `models/pdf417_yolox_tiny.onnx` (~20.1 MB) |

---

## 3. Quick Start

### Install

```bash
git clone https://github.com/SohanDS07/Pdf417-and-MRZ-detection.git
cd Pdf417-and-MRZ-detection
pip install -r requirements.txt
```

### CLI Usage

```bash
python pdf417_guard.py --image path/to/passport.jpg --output masked_passport.jpg
```

Optional flags:
- `--model`: Path to `.onnx` weights (defaults to `models/pdf417_yolox_tiny.onnx`)
- `--conf`: Confidence threshold (default `0.80`)
- `--pad`: Extra pixel padding around each detected box (default `6`)

### Python API

```python
import cv2
from pdf417_guard import PDF417Guard

guard = PDF417Guard()  # loads models/pdf417_yolox_tiny.onnx on CPU
image_bgr = cv2.imread("passport.jpg")

masked_bgr, detections = guard.mask(image_bgr, pad_px=6)
for det in detections:
    print(f"PDF417 @ ({det.x1:.0f}, {det.y1:.0f}, {det.x2:.0f}, {det.y2:.0f}) conf={det.confidence:.2f}")
```

---

## 4. Model 2: Direct MRZ-Line Detection (`YOLOX-MRZ`)

While **Model 1 (`passport-pdf417-guard`)** fixed the PDF417 failure mode in production, climbing the engineering decision ladder led to a cleaner, higher-accuracy primary architecture:

1. **Tune existing detector thresholds (`DocAligner` / `MRZScanner`)** — *Rejected.* Traded false barcode locks for missed faint MRZs on mobile captures.
2. **Use contour heuristics or `pyzbar` to locate barcodes** — *Rejected.* Brittle under glare, skew, and low-resolution images.
3. **Model 1 — Detect and mask PDF417 before OCR (This Repo)** — Eliminates PDF417 interference while keeping existing downstream OCR/MRZ models.
4. **Model 2 — Detect MRZ lines directly (`YOLOX-MRZ`)** — *Primary Production Solution.* Instead of masking distractors one by one, a dedicated detector locates `MRZ_line_1`, `MRZ_line_2`, and `MRZ_line_3` directly in a single pass, crops the exact MRZ region, and sends it straight to recognition.

### Model 1 vs. Model 2

| Aspect | Model 1: PDF417 Guard (`this repo`) | Model 2: Direct MRZ Detection (`YOLOX-MRZ`) |
| :--- | :--- | :--- |
| **Strategy** | Detect PDF417 -> mask white -> run generic MRZ/OCR | Detect MRZ lines directly -> crop -> recognize |
| **Accuracy on real-world passports** | High (removes PDF417 false positives) | **Highest** (ignores barcodes, stamps, holograms, and glare) |
| **Pipeline overhead** | 2 detection passes (PDF417 + MRZ) | 1 detection pass (MRZ only) |
| **Availability** | Open-source (`models/pdf417_yolox_tiny.onnx`) | Production model (weights private) |

### Test Model 2 (Direct MRZ-Line Detector)

> [!TIP]
> We cannot publish or push the `YOLOX-MRZ` (Model 2) weights because the model is confidential and active in our production product. You can test the live model directly using the button below.

[![Launch Live YOLOX-MRZ Demo](https://img.shields.io/badge/Launch%20Live%20Demo-YOLOX--MRZ-2da44e?style=for-the-badge&logo=fastapi&logoColor=white)](https://your-demo-link.example.com)

*(Replace `https://your-demo-link.example.com` with your Hugging Face Space or hosted API URL.)*

---

## 5. Training & ONNX Export (Model 1)

The training and ONNX export workflow for `pdf417_yolox_tiny.onnx` is documented in [`notebooks/train_pdf417_yolox_tiny.ipynb`](notebooks/train_pdf417_yolox_tiny.ipynb):

1. Pulls a labeled dataset via Roboflow using `ROBOFLOW_API_KEY` from the environment (no hardcoded secrets).
2. Filters annotations down to the single `PDF417` class and converts YOLO labels to COCO format.
3. Fine-tunes `yolox_tiny.pth` for 60 epochs at `640 x 640`.
4. Exports to `pdf417_yolox_tiny.onnx` (ONNX opset 11).

---

## Repository Structure

```text
Pdf417-and-MRZ-detection/
├── .github/workflows/
│   └── ci.yml                         # Automated pytest CI (Python 3.10–3.12)
├── models/
│   └── pdf417_yolox_tiny.onnx         # Model 1: Fine-tuned YOLOX-Tiny PDF417 detector
├── notebooks/
│   └── train_pdf417_yolox_tiny.ipynb  # Training & ONNX export notebook
├── tests/
│   └── test_pdf417_guard.py           # Unit & ONNX inference tests
├── pdf417_guard.py                    # Standalone ONNX detector, masker & CLI
├── requirements.txt                   # Minimal runtime dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Running Tests

```bash
pytest -v
```

---

## License

Released under the [MIT License](LICENSE).
