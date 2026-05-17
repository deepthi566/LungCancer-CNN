# Lung Cancer Prediction Using CNN

An AI-based lung cancer prediction system developed using Convolutional Neural Networks (CNNs) and Transfer Learning with MobileNetV2 to classify CT scan images as benign or malignant. The project aims to support early lung cancer detection through automated medical image analysis and real-time prediction.

---

## Problem Statement

Lung cancer is one of the leading causes of cancer-related deaths worldwide, mainly due to delayed diagnosis and limitations in manual CT scan analysis, which is time-consuming and prone to human error. To address this issue, this project proposes a CNN-based lung cancer prediction system that automatically classifies CT scan images as benign or malignant using deep learning and transfer learning with MobileNetV2. The system also includes a Streamlit-based web application for real-time prediction, providing a faster and more reliable diagnostic support tool.

---

## Features

- CT scan image classification
- Deep Learning using CNN
- Transfer Learning with MobileNetV2
- Image preprocessing and augmentation
- Real-time prediction using Streamlit
- Automated feature extraction
- User-friendly web interface

---

## Tech Stack

- Python
- TensorFlow / Keras
- MobileNetV2
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Streamlit

---

## Dataset

Dataset used:
- LIDC-IDRI (Lung Image Database Consortium Image Collection)

The dataset contains annotated lung CT scan images used for training and evaluation.

---

## Workflow

1. Data Collection
2. Image Preprocessing
3. Data Augmentation
4. CNN Model Training
5. Transfer Learning using MobileNetV2
6. Model Evaluation
7. Streamlit Deployment

---

## Model Performance

- Accuracy: 93%
- AUC-ROC: 0.96
- High sensitivity and reliable classification performance on CT scan images

---

## Project Structure

```bash
Lung-Cancer-Prediction/
│
├── dataset/
├── models/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── screenshots/
