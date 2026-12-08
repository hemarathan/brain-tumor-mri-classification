# Brain Tumor MRI Classification Using Transfer Learning with EfficientNetB0

A deep learning pipeline for classifying brain MRI scans into four categories—**Glioma**, **Meningioma**, **No Tumor**, and **Pituitary Tumor**—using ImageNet-pretrained **EfficientNetB0**, two-phase fine-tuning, **Grad-CAM** visual explanations, and confidence thresholding for clinical decision support.

---

## Overview

Manual interpretation of brain MRI scans is time-consuming and subject to inter-observer variability, particularly when distinguishing visually similar tumor types such as **glioma** and **meningioma**. This project evaluates transfer learning with **EfficientNetB0** against **ResNet50** on a balanced 4-class MRI benchmark, pairs predictions with Grad-CAM heatmaps to verify tumor localization, and analyzes prediction confidence to flag uncertain cases for specialist review.

> **Note:** This project is an academic machine vision prototype developed for **CECS 553 (Machine Vision)** and is not a certified medical diagnostic device.

---

## Dataset

* **Source:** Brain Tumor MRI Dataset by Masoud Nickparvar on [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
* **Total Images:** 7,200 MRI scans across 4 balanced classes (1,800 images per class: `glioma`, `meningioma`, `notumor`, `pituitary`)
* **Data Split:**
  * **Training set:** 4,480 images (1,120 per class after stratified split from the 5,600 training pool)
  * **Validation set:** 1,120 images (stratified split for model selection, learning rate scheduling, and early stopping)
  * **Test set:** 1,600 images (400 per class; held out completely unseen until final evaluation)
* **Input Resolution & Scaling:** All images are loaded as 3-channel RGB at `224 x 224` and kept in the `0.0–255.0` pixel range so EfficientNetB0's internal rescaling layer handles normalization directly.

---

## Methodology & Architecture

### 1. Data Augmentation (Training Only)
Applied exclusively to the training set (validation and test sets remain un-augmented):
* Random horizontal flip (`tf.image.random_flip_left_right`)
* Random brightness adjustment (`max_delta=30` / brightness jitter)
* Random contrast adjustment (`lower=0.8, upper=1.2`)
* Pixel clipping to `[0.0, 255.0]`

### 2. Model Architecture
* **Backbone:** `EfficientNetB0` (`weights='imagenet'`, `include_top=False`, `input_shape=(224, 224, 3)`) — `4,049,571` backbone parameters
* **Custom Classification Head** (`363,908` head parameters; `4,416,039` total parameters):
  * `GlobalAveragePooling2D`
  * `BatchNormalization`
  * `Dense(256, activation='relu')` + `Dropout(0.5)`
  * `Dense(128, activation='relu')` + `Dropout(0.3)`
  * `Dense(4, activation='softmax')`

### 3. Two-Phase Training Strategy
* **Phase 1 (Frozen Base):** Train the custom head with the EfficientNetB0 backbone frozen (`Adam`, `lr=0.001`, `CategoricalCrossentropy(label_smoothing=0.1)`).
* **Phase 2 (Fine-Tuning):** Unfreeze the last 15 layers of the EfficientNetB0 base while keeping earlier layers frozen, using a low learning rate (`lr=0.000001`) with `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`, saving the best weights to `best_eff_model_finetuned.keras`.

---

## Results & Evaluation

Evaluated on the held-out **1,600-image test set**:

| Metric / Class | EfficientNetB0 | ResNet50 |
| :--- | :---: | :---: |
| **Overall Test Accuracy** | **93.25%** | 86.0% |
| **Macro AUC** | **0.9871** | — |
| **Macro F1** | **0.9308** | 0.8554 |
| **Glioma F1** | **0.876** | 0.7791 |
| **Meningioma F1** | **0.911** | 0.7970 |
| **No Tumor F1** | **0.954** | 0.8941 |
| **Pituitary F1** | **0.983** | 0.9516 |

### Key Takeaways
* **Strongest on No Tumor & Pituitary:** Near-perfect detection (`100.0%` recall on No Tumor; `99.8%` on Pituitary).
* **Primary Error Mode (Glioma vs. Meningioma):** Most misclassifications occur between glioma and meningioma due to overlapping appearance and diffuse glioma boundaries.
* **Interpretability (Grad-CAM):** Heatmaps confirm that EfficientNetB0 focuses on tumor regions rather than background noise, with errors concentrated around ambiguous tumor margins.
* **Confidence Thresholding:** Correct predictions average higher confidence (~89–90%) than incorrect ones (~63.5–65.9%). Using an **80% confidence threshold** allows high-confidence predictions to proceed while flagging lower-confidence scans for radiologist review.

---

## Future Work
* Train and validate on larger, multi-center clinical cohorts and external hospital datasets
* Extend support to 3D volumetric MRI scans and multi-modal clinical metadata/reports
* Package the model, Grad-CAM overlays, and confidence thresholding into a clinical decision-support interface

---

## References
1. M. Nickparvar, *Brain Tumor MRI Dataset*, Kaggle, 2021. https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
2. M. Tan and Q. V. Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML, 2019. https://arxiv.org/abs/1905.11946
3. K. He et al., *Deep Residual Learning for Image Recognition*, CVPR, 2016. https://arxiv.org/abs/1512.03385
4. R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV, 2017. https://arxiv.org/abs/1610.02391
```[cite: 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42]

