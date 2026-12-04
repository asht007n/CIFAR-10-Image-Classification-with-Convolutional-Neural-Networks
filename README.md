# CIFAR-10 Image Classification with Convolutional Neural Networks

A supervised multi-class image classification project comparing two CNN architectures on the CIFAR-10 dataset. Built in Python using TensorFlow/Keras as the final project for *Introduction to Machine Learning* (MTH 3320) at St. John's University.

## Overview

The goal of this project was to build and compare convolutional neural networks for classifying 32×32 color images into 10 object categories (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). Two models were trained and evaluated to study how network depth and dropout regularization affect training behavior and generalization to unseen data.

## Dataset

- **CIFAR-10**: 60,000 32×32 RGB images across 10 classes
- 50,000 training images / 10,000 test images
- Pixel values normalized to [0, 1]
- Labels one-hot encoded for multi-class classification

## Models

**Model 1: Baseline CNN**
- 2 convolutional layers (32, 64 filters) with ReLU activation
- 2 max-pooling layers
- 1 dense hidden layer (64 units)
- Softmax output layer
- ~167K trainable parameters

**Model 2: Deeper CNN with Dropout**
- 3 convolutional layers (32, 64, 64 filters) with ReLU activation
- 2 max-pooling layers
- 1 dense hidden layer (64 units) + Dropout (0.5)
- Softmax output layer
- ~122K trainable parameters

Both models were trained for 10 epochs using the Adam optimizer with categorical cross-entropy loss and a 20% validation split.

## Results

| Model | Submitted report (PDF) | Notebook re-run |
|-------|------------------------|-----------------|
| CNN Model 1 | 66.6% accuracy, 1.008 loss | 68.1% accuracy, 0.969 loss |
| CNN Model 2 | 68.7% accuracy, 0.888 loss | 67.8% accuracy, 0.921 loss |

Training wasn't seeded, so results change slightly from run to run. The PDF is the version submitted for the course, and the notebook holds a later run.

**Key findings:**
- Model 2 had the lower test loss in both runs, but its accuracy advantage in the submitted run didn't hold up on the re-run. Overall the two models perform about the same, at roughly 67% to 69% accuracy.
- Model 1 showed signs of overfitting: training accuracy kept climbing while validation accuracy leveled off and validation loss started to rise in later epochs.
- Model 2's dropout kept training and validation accuracy close together, with validation loss still falling at the end of training.
- Both models did well on visually distinct classes (ship, automobile, truck, frog) and struggled with visually similar animal classes (cat, dog, bird, deer), which are hard to tell apart at 32×32 pixels.

## What I'd Improve Next

1. **Data augmentation:** random flips, crops, and rotations to reduce overfitting further than dropout alone.
2. **Batch normalization:** to stabilize training and help convergence.
3. **More epochs with early stopping:** 10 epochs is short, especially with augmentation.
4. **Transfer learning:** pretrained models such as ResNet or VGG can reach much higher accuracy on CIFAR-10.
5. **Class-focused fixes:** class-weighted loss or targeted augmentation for the weaker animal classes.
6. **A fixed random seed:** so results can be reproduced exactly.

## Tech Stack

- Python 3
- TensorFlow / Keras
- NumPy, pandas
- scikit-learn (classification report, confusion matrix)
- matplotlib

## Files

- `Ashton_ML_Final.ipynb`: full notebook with code, output, and written analysis
- `Ashton_ML_Final.pdf`: the submitted report
