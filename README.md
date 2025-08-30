# Sign Language Detection and Conversion System

A machine learning-powered system that detects and interprets sign language gestures from images or video frames and converts them into corresponding text or speech.

## Project Overview

This project explores computer vision, machine learning, and deep learning approaches to create a functional pipeline where a camera captures sign language gestures, the model classifies them, and the system outputs the translated word/sentence.

## Features

- **Data Pipeline**: Preprocessing of sign language datasets with augmentation
- **Multiple Models**: Random Forest baseline, MLP, and CNN implementations
- **Real-time Detection**: Live webcam integration for gesture recognition
- **Text-to-Speech**: Audio output of detected signs
- **Model Comparison**: Comprehensive evaluation with accuracy, F1-score, and confusion matrices

## Project Structure

```
SignLanguageDetection/
├── data/                          # Dataset storage
├── notebooks/                     # Jupyter notebooks
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_neural_networks.ipynb
│   └── 05_model_evaluation.ipynb
├── src/                          # Source code
│   ├── data_pipeline.py
│   ├── models.py
│   ├── training.py
│   ├── inference.py
│   └── utils.py
├── models/                       # Saved model checkpoints
├── app/                         # Real-time application
│   └── real_time_detector.py
├── requirements.txt
└── README.md
```

## Installation

1. Create a conda environment:
```bash
conda create -n sign_language python=3.9
conda activate sign_language
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training Models
1. Run data preprocessing: `notebooks/01_data_preprocessing.ipynb`
2. Explore data: `notebooks/02_exploratory_analysis.ipynb`
3. Train baseline model: `notebooks/03_baseline_model.ipynb`
4. Train neural networks: `notebooks/04_neural_networks.ipynb`
5. Evaluate models: `notebooks/05_model_evaluation.ipynb`

### Real-time Detection
```bash
python app/real_time_detector.py
```

## Technical Stack

- **Framework**: PyTorch
- **Computer Vision**: OpenCV, MediaPipe
- **Data Science**: pandas, numpy, matplotlib, scikit-learn
- **Development**: Jupyter Notebook via Anaconda
- **Hardware**: CPU/GPU (CUDA support)

## Models

1. **Baseline**: Random Forest classifier on extracted features
2. **MLP**: Multi-Layer Perceptron for classification
3. **CNN**: Convolutional Neural Network with transfer learning options

## Performance Metrics

- Accuracy
- F1-score
- Confusion Matrix
- Per-class precision and recall

## Future Enhancements

- Sequence detection for continuous sign recognition
- Integration with video conferencing platforms
- Multi-language sign language support
