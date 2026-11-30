# passport-mrz-pdf417-guard

**Mask PDF417 barcodes out of real-world passport images before document aligners or MRZ detectors lock onto them.**

`20.1 MB ONNX` · `CPU-only` · `Zero PyTorch at inference`

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1f6feb?style=flat-square&logo=python&logoColor=white)](#3-quick-start)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-0969da?style=flat-square&logo=onnx&logoColor=white)](#2-how-model-1-passport-pdf417-guard-works)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](#3-quick-start)
[![CI](https://github.com/SohanDS07/passport-mrz-pdf417-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/SohanDS07/passport-mrz-pdf417-guard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-6e7781?style=flat-square)](LICENSE)

---

## Why We Built This (The Business Problem)

In automated **KYC and identity verification**, passport onboarding relies on fast, accurate Machine Readable Zone (MRZ) extraction. While off-the-shelf document aligners and MRZ detectors (`DocAligner`, `MRZScanner`, and similar OCR pipelines) perform well on clean benchmark scans, they break down in **real-world mobile capture**.

Many passports carry a dense **PDF417 2D barcode** on the data or back page. Under mobile camera glare, skew, or JPEG compression, those high-contrast barcode rows look like text lines—causing alignment and MRZ models to lock onto the barcode instead of the MRZ. In production, this leads to:
- **Failed automated verifications & customer drop-off** during onboarding.
- **Higher manual review costs** when garbled or empty MRZ crops fall back to human ops teams.
- **Wasted compute & latency** from retrying or re-aligning corrupted document crops.

To eliminate this bottleneck on standard CPU infrastructure, we built two production solutions:
- **Model 1 (`passport-pdf417-guard`)**: An open-source, CPU-only ONNX preprocessing guard that detects and masks PDF417 barcodes before existing aligners and OCR run.
- **Model 2 (`Direct MRZ Detector`)**: Our single-pass MRZ-line detector that locates `MRZ_line_1`, `MRZ_line_2`, and `MRZ_line_3` directly—ignoring barcodes, stamps, holograms, and glare altogether.

---

## Architecture Overview

```mermaid
flowchart TB
    Input(["Passport Image (BGR)"])

    subgraph M1["Model 1: PDF417 Guard (Open-Source)"]
        direction TB
        M1A("Letterbox 640x640") --> M1B("PDF417 ONNX Detector")
        M1B --> M1C{"PDF417 Found?\nconf > 0.80"}
        M1C -- "Yes" --> M1D("White Mask + 6px Pad")
        M1C -- "No" --> M1E("Pass Through")
        M1D --> M1F("Aligner & OCR")
        M1E --> M1F
    end

    subgraph M2["Model 2: Direct MRZ (Production)"]
        direction TB
        M2A("Letterbox 640x640") --> M2B("Direct MRZ Detector")
        M2B --> M2C("Detect MRZ Lines 1-3")
        M2C --> M2D("Merge + 6.2 Aspect Guard")
        M2D --> M2E("MRZ Recognition")
    end

    Input --> M1A
    Input --> M2A
    M1F --> Out(["Extracted MRZ Text"])
    M2E --> Out

    classDef io fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:2px;
    classDef m1 fill:#1d4ed8,stroke:#60a5fa,color:#ffffff,stroke-width:1.5px;
    classDef m2 fill:#047857,stroke:#34d399,color:#ffffff,stroke-width:1.5px;
    classDef gate fill:#b45309,stroke:#fbbf24,color:#ffffff,stroke-width:1.5px;
    classDef neutral fill:#334155,stroke:#94a3b8,color:#f8fafc,stroke-width:1.5px;

    class Input,Out io;
    class M1A,M1B,M1D,M1F m1;
    class M1C gate;
    class M1E neutral;
    class M2A,M2B,M2C,M2D,M2E m2;

    style M1 fill:#0f172a,stroke:#3b82f6,stroke-width:1.5px,color:#e2e8f0
    style M2 fill:#0f172a,stroke:#10b981,stroke-width:1.5px,color:#e2e8f0
```

---

## Visual Examples

### Model 1: PDF417 Guard (Preprocessing)
*Detects and masks the PDF417 barcode with `+6 px` white padding so downstream document aligners and OCR lock onto the MRZ instead of the barcode.*

![Model 1: PDF417 Guard Before and After](docs/model1_pdf417_guard_demo.png)

*Even when a full-width PDF417 barcode spans from under the photo to the right edge immediately above the MRZ, Model 1 cleanly masks the entire barcode strip without clipping the MRZ lines below.*

![Model 1: Full-Width PDF417 Adjacent to MRZ](docs/model1_pdf417_fullwidth_demo.png)

### Model 2: Direct MRZ-Line Detection
*Ignores barcodes and background distractors in a single pass, detects individual MRZ lines, and merges them with the `6.2` aspect-ratio guard for recognition.*

![Model 2: Direct MRZ-Line Detection](docs/model2_direct_mrz_demo.png)

---

## Index & Overview

| Solution | Role | Accuracy | Status & Link |
| :--- | :--- | :--- | :--- |
| **Model 1: `passport-pdf417-guard`** | Detects & masks PDF417 barcodes before OCR | High (fixes barcode interference) | Open-source (weights + code included) · [Model 1 Details](#1-the-pdf417-problem) |
| **Model 2: `Direct MRZ Detector` (Recommended)** | Detects MRZ lines directly in one pass | **Best** (immune to barcodes, stamps, glare) | Confidential (production weights private) · [Model 2 Details](#4-model-2-direct-mrz-line-detection) |

> [!NOTE]
> The **Model 2** weights are confidential and active in production, so only the architecture and inference design are documented here while **Model 1 (`passport-pdf417-guard`)** is open-sourced in full.

---

## Production Engineering & ML Design Highlights

- **Zero-PyTorch CPU Deployment:** Exported a lightweight `20.1 MB` ONNX object detector (opset 11) and implemented stride `(8, 16, 32)` decoding and greedy NMS in pure NumPy/OpenCV via `onnxruntime`, eliminating heavy deep-learning runtime dependencies at inference.
- **Focused Dataset Curation:** Filtered a 41-class passport dataset (`2,120` training images) down to the single `PDF417` class and converted YOLO annotations to COCO format so the detector learns high-precision barcode localization without label noise.
- **Conservative Masking Guardrails:** Uses a high confidence threshold (`0.80`) and `6 px` padding on a non-mutating image copy so genuine text lines are never accidentally masked.
- **Geometry-Aware MRZ Merging (Model 2):** Sorts top detected MRZ lines top-to-bottom, enforces a minimum width-to-height aspect ratio (`6.2`) for standard TD3/TD1 MRZ strips, and adds `3%` horizontal safety padding before recognition.

---

## 1. The PDF417 Problem

In clean benchmark datasets, off-the-shelf document aligners and MRZ detectors (`DocAligner`, `MRZScanner`, and similar OCR pipelines) perform well.

In **real-world production**, many passports carry a dense **PDF417 2D barcode** on the data or back page. Under mobile camera glare, skew, or compression, those high-contrast barcode rows resemble text lines. As a result, document and MRZ detectors frequently lock onto the PDF417 barcode instead of the Machine Readable Zone (MRZ), or corrupt the alignment crop.

**Model 1 (`passport-pdf417-guard`)** solves this as a lightweight preprocessing guard: it detects the PDF417 region with a fine-tuned ONNX detector and masks it out before downstream OCR runs.

---

## 2. How Model 1 (`passport-pdf417-guard`) Works

```mermaid
flowchart LR
    A(["Passport Image"]) --> B("Letterbox 640x640")
    B --> C("ONNX Detector")
    C --> D{"PDF417 Found?\nconf > 0.80"}
    D -- "Yes" --> E("White Mask + 6px Pad")
    D -- "No" --> F("Pass Through")
    E --> G(["Clean Image -> OCR"])
    F --> G

    classDef io fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:2px;
    classDef step fill:#1d4ed8,stroke:#60a5fa,color:#ffffff,stroke-width:1.5px;
    classDef gate fill:#b45309,stroke:#fbbf24,color:#ffffff,stroke-width:1.5px;
    classDef neutral fill:#334155,stroke:#94a3b8,color:#f8fafc,stroke-width:1.5px;

    class A,G io;
    class B,C,E step;
    class D gate;
    class F neutral;
```

### Model Specs

| Property | Value |
| :--- | :--- |
| **Model Type** | Lightweight Single-Class Object Detector (ONNX) |
| **Input** | `640 x 640` BGR, letterbox padded (`114`), NCHW `float32` |
| **Classes** | `1` (`PDF417`) |
| **Default Thresholds** | `conf = 0.80`, `nms_iou = 0.45`, `mask_pad = 6 px` |
| **Runtime** | `onnxruntime` (CPU), no PyTorch required |
| **Artifact** | `models/pdf417_yolox_tiny.onnx` (~20.1 MB) |

---

## 3. Quick Start

### Install

```bash
git clone https://github.com/SohanDS07/passport-mrz-pdf417-guard.git
cd passport-mrz-pdf417-guard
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

## 4. Model 2: Direct MRZ-Line Detection

While **Model 1 (`passport-pdf417-guard`)** fixed the PDF417 failure mode in production, climbing the engineering decision ladder led to a cleaner, higher-accuracy primary architecture:

1. **Tune existing detector thresholds (`DocAligner` / `MRZScanner`)** — *Rejected.* Traded false barcode locks for missed faint MRZs on mobile captures.
2. **Use contour heuristics or `pyzbar` to locate barcodes** — *Rejected.* Brittle under glare, skew, and low-resolution images.
3. **Model 1 — Detect and mask PDF417 before OCR (This Repo)** — Eliminates PDF417 interference while keeping existing downstream OCR/MRZ models.
4. **Model 2 — Detect MRZ lines directly** — *Primary Production Solution.* Instead of masking distractors one by one, a dedicated detector locates `MRZ_line_1`, `MRZ_line_2`, and `MRZ_line_3` directly in a single pass, crops the exact MRZ region, and sends it straight to recognition.

### Model 1 vs. Model 2

| Aspect | Model 1: PDF417 Guard (`this repo`) | Model 2: Direct MRZ Detection |
| :--- | :--- | :--- |
| **Strategy** | Detect PDF417 -> mask white -> run generic MRZ/OCR | Detect MRZ lines directly -> crop -> recognize |
| **Accuracy on real-world passports** | High (removes PDF417 false positives) | **Highest** (ignores barcodes, stamps, holograms, and glare) |
| **Pipeline overhead** | 2 detection passes (PDF417 + MRZ) | 1 detection pass (MRZ only) |
| **Availability** | Open-source (`models/pdf417_yolox_tiny.onnx`) | Production model (weights private) |

---

## 5. Training & ONNX Export (Model 1)

The training and ONNX export workflow for `pdf417_yolox_tiny.onnx` is documented in [`notebooks/train_pdf417_yolox_tiny.ipynb`](notebooks/train_pdf417_yolox_tiny.ipynb):

1. Pulls a labeled dataset via Roboflow using `ROBOFLOW_API_KEY` from the environment (no hardcoded secrets).
2. Filters annotations down to the single `PDF417` class and converts YOLO labels to COCO format.
3. Fine-tunes the base detector for 60 epochs at `640 x 640`.
4. Exports to `pdf417_yolox_tiny.onnx` (ONNX opset 11).

---

## Repository Structure

```text
passport-mrz-pdf417-guard/
├── .github/workflows/
│   └── ci.yml                         # Automated pytest CI (Python 3.10–3.12)
├── docs/
│   ├── model1_pdf417_guard_demo.png     # Model 1 before/after visual example
│   ├── model1_pdf417_fullwidth_demo.png # Model 1 full-width barcode adjacent to MRZ
│   └── model2_direct_mrz_demo.png       # Model 2 direct MRZ detection visual example
├── models/
│   └── pdf417_yolox_tiny.onnx         # Model 1: Fine-tuned ONNX PDF417 detector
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
