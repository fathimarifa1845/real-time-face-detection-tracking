# Real-Time Face Detection & Tracking

A deep learning-based real-time face detection and tracking system built using TensorFlow/Keras, VGG16, OpenCV, and Albumentations.

## Project Overview

This project detects faces from images and live webcam video using a custom deep learning model.

The model performs two tasks:

1. Face Classification – Determines whether a face is present.
2. Face Localization – Predicts the bounding box coordinates of the detected face.

## Technologies Used

- Python
- TensorFlow 2.20
- Keras
- VGG16
- OpenCV
- NumPy
- Albumentations
- Matplotlib
- LabelMe

## Model Architecture

The model uses VGG16 as the feature extraction backbone.

The extracted features are passed through two branches:

### Classification Branch
Predicts the probability of a face being present.

### Localization Branch
Predicts the bounding box:

[x_min, y_min, x_max, y_max]

## Data Pipeline

The project includes:

- Image collection using OpenCV
- Bounding-box annotation using LabelMe
- Image augmentation using Albumentations
- Image resizing to 120 × 120
- Pixel normalization
- TensorFlow data pipeline using `tf.data`

## Data Augmentation

The following techniques were applied:

- Random Crop
- Horizontal Flip
- Vertical Flip
- Random Brightness/Contrast
- Random Gamma
- RGB Shift

## Training

A custom training pipeline was implemented using TensorFlow's `GradientTape`.

The total training loss combines:

- Binary Crossentropy for classification
- Custom localization loss for bounding-box regression

## Real-Time Detection

The trained model is used with OpenCV to perform real-time face detection through a webcam.

The system displays:

- Detected face bounding box
- Face label
- Prediction confidence

## Project Workflow

Camera/Image
↓
Preprocessing
↓
VGG16 Feature Extraction
↓
Classification + Localization
↓
Bounding Box Prediction
↓
Real-Time Visualization

## Future Improvements

- Increase the size and diversity of the training dataset
- Improve bounding-box localization accuracy
- Add multiple-face detection
- Experiment with IoU-based localization losses
- Deploy the model as a web application

## Author

Fathima Rifa
