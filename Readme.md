
# AI-Driven RF Interference Detection System

This project builds a complete end-to-end pipeline for generating synthetic RF signals, simulating interference (jamming), and classifying the interference level using both classical machine learning and deep learning.

Everything runs locally on a laptop. No hardware or SDR is required.



## Overview

The system does four main things:

1. Generates synthetic RF-like signals

   * sine waves
   * BPSK-like modulated signals
   * pulsed/radar-style signals

2. Simulates interference (jamming)

   * noise jamming
   * sweep (chirp) jamming
   * burst jamming
   * constant-wave (CW) jamming

3. Builds a labeled dataset
   Each sample is labeled as:

   * Normal
   * Degraded
   * Jammed

4. Trains two machine learning models

   * A RandomForest using handcrafted features
   * A CNN trained on spectrograms

The pipeline is designed to look and feel like a simple software-only version of what’s used in spectrum monitoring, electronic warfare, and RF anomaly detection.



## Features

### Signal Generation

Generates clean RF-like signals with random parameters so the dataset has natural variation.

### Jamming Simulation

Adds interference of varying types and intensities to produce Normal, Degraded, and Jammed signals.

### Dataset Builder

Automatically creates large labeled datasets and saves them to `.npz` files.

### Machine Learning

RandomForest

* Uses time and frequency domain features
* Achieves around 95% accuracy
* Distinguishes Normal/Degraded/Jammed very well

CNN

* Uses spectrogram “images”
* Shows how a deep learning model performs on time-frequency data
* Achieves around 63% accuracy with current settings
* Useful for comparing classical ML vs CNNs

### Visualization Demo

`demo_generate_and_classify.py`:

* Generates a single signal with a random jamming type
* Plots the waveform and spectrogram
* Shows true label, RandomForest prediction, and CNN prediction



## Project Structure


RF-Interference-Detection/
│
├── signal_gen.py
├── jamming.py
├── dataset.py
├── features.py
├── spectrogram_features.py
├── cnn_model.py
├── train_classical.py
├── train_cnn.py
├── demo_generate_and_classify.py
│
├── data/
│   └── rf_signals_3k.npz
│
├── models/
│   ├── rf_classifier.joblib
│   └── cnn_spectrogram.pth
│
└── README.md




## How to Run the Pipeline

### 1. Install dependencies


pip install numpy scipy matplotlib scikit-learn torch torchvision torchaudio seaborn joblib


### 2. Generate a dataset


python dataset.py


### 3. Train the RandomForest model


python train_classical.py


This will also save the model to `models/rf_classifier.joblib`.

### 4. Train the CNN model


python train_cnn.py


This will save `models/cnn_spectrogram.pth`.

### 5. Run the demo (waveform + spectrogram + predictions)


python demo_generate_and_classify.py


A plot window will open showing the signal and its spectrogram, and the console will print the model predictions.



## Results Summary

### RandomForest (handcrafted features)

* About 95% accuracy
* Very strong at separating Normal vs Degraded vs Jammed
* Uses features like RMS, peak-to-average, dominant frequency, bandwidth, etc.

### CNN (spectrogram-based)

* About 63% accuracy
* Works on low-resolution spectrograms
* Useful for demonstrating a deep learning approach
* Performance can be improved with larger spectrograms, deeper models, or more training time



## Notes and Future Improvements

Some possible extensions:

* Increase the resolution of the spectrograms
* Use a larger CNN or add another convolutional layer
* Add more modulation types (QPSK, QAM, OFDM, etc.)
* Test real SDR data in the future
* Build a simple dashboard for real-time spectrum displays



If you'd like, I can also generate:

* A simplified architecture diagram file
* A version of the README with images/screenshot placeholders
* A short resume-ready project summary

Just let me know.
