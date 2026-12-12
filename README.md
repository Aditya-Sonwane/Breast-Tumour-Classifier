# Breast Tumour Classifier

A machine learning web app that classifies a breast tumour as **benign** or **malignant** from 30 cell-nucleus measurements.

The user enters the measurements in a Streamlit form and receives a result with a malignancy probability. The model is an AdaBoost classifier trained on the Breast Cancer Wisconsin (Diagnostic) dataset.

> **Disclaimer:** this is an educational project, not a medical device. It must not be used for diagnosis or treatment decisions.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-AdaBoost-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)
- [Troubleshooting](#troubleshooting)

## Features

- Single-page form for the 30 measurements, with a predict button.
- Result of likely benign, uncertain or likely malignant, based on a calibrated probability.
- The model trains automatically on first launch if no saved model is found.

## Project Structure

```
tumour-classifier/
├── app.py                    # Streamlit application
├── train.py                  # Training, tuning and evaluation script
├── requirements.txt          # Python dependencies
├── src/
│   └── model.py              # Data loading, feature list, model definition
├── data/
│   └── breast_cancer.csv     # Breast Cancer Wisconsin (Diagnostic), 569 samples
└── models/                   # Created by train.py (model.joblib, metrics.json)
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/Aditya-Sonwane/Breast-Tumour-Classifier.git
cd tumour-classifier

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

Train the model, then start the app:

```bash
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. Running `train.py` first is optional: the app trains the model itself on first launch.

### Inputs

Ten measurements of the cell nuclei, each given as mean, standard error and worst (largest) value, for 30 inputs in total: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension.

### Output

A malignancy probability and a result band:

| Probability of malignant | Result |
|---|---|
| Under 20% | Likely benign |
| 20% – 50% | Uncertain |
| 50% or more | Likely malignant |

## Dataset

Breast Cancer Wisconsin (Diagnostic) dataset: 569 samples (357 benign, 212 malignant), computed from digitised images of fine-needle aspirates of breast masses. The `id` column is dropped. There are no missing values or duplicate samples.

The dataset is small. A few hundred samples cannot support strong claims, so the metrics below are estimates with a wide margin of error.

## Methodology

1. **Split:** 80% training (455 samples) / 20% test (114 samples), stratified by class, `random_state=42`.
2. **Model:** `AdaBoostClassifier` with depth-1 decision trees (stumps) as weak learners.
3. **Tuning:** grid search over `n_estimators` {50, 100, 200, 300} and `learning_rate` {0.1, 0.3, 0.5, 1.0}, scored by accuracy with 5-fold stratified cross-validation repeated 3 times. Selected: 200 stumps, learning rate 1.0.
4. **Calibration:** the deployed model wraps AdaBoost in sigmoid probability calibration, because raw AdaBoost scores are compressed and do not behave like probabilities.
5. **Evaluation:** the test set is used once. The final model is refit on all samples for the app.

## Results

Cross-validation on the training data:

| Model | Accuracy |
|---|---|
| Single stump | 89.7% |
| Decision tree | 92.2% |
| Logistic regression | 97.6% |
| **AdaBoost (tuned)** | **97.4%** |

Test set (114 samples):

| Metric | Value |
|---|---|
| Accuracy | 97.4% (111 of 114) |
| Precision (malignant) | 100% |
| Recall (malignant) | 92.9% (3 of 42 malignant missed) |
| F1 | 0.963 |
| ROC AUC | 0.993 |

Confusion matrix on the test set (rows: actual, columns: predicted):

| | Benign | Malignant |
|---|---|---|
| **Benign** | 72 | 0 |
| **Malignant** | 3 | 39 |

Notes on interpretation:
- Training accuracy is 100% because boosting keeps fitting the hardest samples, so the cross-validated figure is the better estimate of performance on new data.
- Logistic regression performs as well as AdaBoost on this dataset. Boosting improves greatly on a single stump but does not beat a simple linear model.
- With 114 test samples, one sample is about 0.9 accuracy points, and missing 3 malignant cases matters more than the headline accuracy suggests.

## Limitations

- **Small dataset.** 569 samples is below what dependable clinical estimates need.
- **Not patient-measurable inputs.** The inputs come from image analysis of cell samples; the app is for people who already have these values.
- **Single source.** The data comes from one study and is not representative of all patients.
- **Missed malignancies.** The model missed 3 of 42 malignant cases on the test set.

## Tech Stack

Python, scikit-learn, pandas, NumPy, joblib, Streamlit.

