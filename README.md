# FaceScan — Facial Expression Analysis System

<p align="center">
  <strong>A web-based facial expression analysis and digital image processing application.</strong>
</p>

FaceScan is a facial expression analysis system built with Python, Flask, OpenCV, MediaPipe, and Machine Learning. It combines image preprocessing, facial landmark analysis, image enhancement, frequency-domain processing, and expression classification in a modern web interface.

Developed as a project for a **Digital Image Processing course**.

## Overview

FaceScan provides an interactive environment for processing facial images and exploring facial expression analysis techniques. Users can upload an image, apply image processing operations, and view analysis results through a web-based interface.

## Features

### Digital Image Processing

- Image upload and preprocessing
- Grayscale conversion
- Histogram equalization
- Gaussian blur for noise reduction
- Image sharpening and edge detection
- Facial image enhancement

### Facial Analysis

- Face detection using MediaPipe
- Facial landmark extraction
- Facial alignment
- Geometric facial feature analysis
- Facial expression classification
- AU12 smile intensity estimation

### Frequency-Domain Analysis

- Fourier Transform
- Frequency magnitude spectrum visualization
- Low-pass filtering
- High-pass filtering

### Evaluation and Interface

- Classification results and evaluation visualizations
- CK+ dataset-based model evaluation
- Chinese, English, and Russian interface
- Light and dark themes
- Flask-based web application

## Technologies

| Technology | Purpose |
| --- | --- |
| Python 3.12 | Core programming language |
| Flask | Web application framework |
| OpenCV | Image processing and computer vision |
| MediaPipe | Facial detection and landmark extraction |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and classification |
| Joblib | Model serialization |
| HTML, CSS, JavaScript | Frontend interface |

## Project Structure

```text
FaceScan/
├── facescan.py
├── facescan_logo.webp
├── requirements.txt
├── README.md
├── .gitignore
├── ckplus_results/
├── training/
│   ├── __init__.py
│   ├── train_mediapipe_ckplus.py
│   ├── train_au_intensity_mediapipe.py
│   └── train_au_intensity.py
└── experiments/
    ├── __init__.py
    ├── evaluate_au12_independent.py
    ├── experiment_au12_balancing.py
    ├── experiment_au12_features.py
    └── experiment_au12_gb_controlled.py
```

> The CK+ dataset, virtual environment, local usage data, and backup files are excluded from version control.

## Installation

### 1. Clone the repository

```bash
git clone git@github.com:ErikTemiraliev/FaceScan.git
cd FaceScan
```

HTTPS alternative:

```bash
git clone https://github.com/ErikTemiraliev/FaceScan.git
cd FaceScan
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run FaceScan

```bash
python facescan.py
```

Open the local address displayed in your terminal by Flask in your web browser.

## Dataset and Model Evaluation

FaceScan uses the **Cohn-Kanade (CK+)** facial expression dataset for model training and evaluation.

The dataset contains labeled facial expression sequences and facial landmark data used in the machine learning experiments.

The dataset itself is not included in this repository because of its size and dataset distribution considerations.

Model evaluation scripts and available result artifacts are organized in `training/`, `experiments/`, and `ckplus_results/`.

## Application Screenshots

Screenshots of the application interface and image processing results can be added here.

<!-- Add screenshots to a screenshots/ folder and embed them below:
![FaceScan Interface](screenshots/facescan_interface.png)
![Image Processing Results](screenshots/image_processing.png)
-->

## Future Improvements

- Improve facial expression classification robustness
- Expand model evaluation on independent datasets
- Enhance facial landmark-based feature extraction
- Improve UI responsiveness and accessibility
- Add more visualization and analysis tools

## Author

**Erik Temiraliev**

GitHub: [@ErikTemiraliev](https://github.com/ErikTemiraliev)

Project Repository: [FaceScan](https://github.com/ErikTemiraliev/FaceScan)

## License

This project is intended for educational and research purposes. A formal license can be added to the repository if needed.
