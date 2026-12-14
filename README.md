# FaceScan — Facial Expression Analysis System

FaceScan is a web-based facial expression analysis system developed using Python, Flask, OpenCV, MediaPipe, and Machine Learning.

The project was developed as part of a Digital Image Processing course.

## Features

- Facial image upload and processing
- Image preprocessing and grayscale conversion
- Histogram equalization
- Gaussian blur for noise reduction
- Face detection and landmark extraction
- Facial alignment
- Image enhancement and edge detection
- Frequency-domain analysis using Fourier Transform
- Facial expression classification
- AU12 smile intensity estimation
- Classification results and evaluation visualizations
- Chinese, English, and Russian interface
- Light and dark themes

## Technologies

- Python 3.12
- Flask
- OpenCV
- MediaPipe
- NumPy
- Scikit-learn
- Joblib
- HTML, CSS, JavaScript

## Project Structure

```text
FaceScan/
├── facescan.py
├── facescan_logo.webp
├── facescan_usage.json
├── requirements.txt
├── README.md
├── .gitignore
├── .venv/
├── CK+/
├── ckplus_results/
├── training/
│   ├── __init__.py
│   ├── train_mediapipe_ckplus.py
│   ├── train_au_intensity_mediapipe.py
│   └── train_au_intensity.py
├── experiments/
│   ├── __init__.py
│   ├── evaluate_au12_independent.py
│   ├── experiment_au12_balancing.py
│   ├── experiment_au12_features.py
│   └── experiment_au12_gb_controlled.py
└── old_files_backup/



EQF
