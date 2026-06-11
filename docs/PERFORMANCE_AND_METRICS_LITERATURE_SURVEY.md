# SSN / Smart AgroAI — Performance Metrics & Literature Survey

**Project:** Integrated Plant Disease Detection & Crop Yield Prediction System  
**Author:** Smart AgroAI Team  
**Last Modified:** January 2026  

---

## 1. System Overview

The system (SSN) integrates:

1. **Plant Disease Detection** — Deep learning–based classification of leaf images into disease classes using transfer learning.
2. **Crop Yield Prediction** — ML-based regression (XGBoost, etc.) using soil, climate, and crop data.
3. **Recommendation Engine** — Fertilizer, disease control, and irrigation recommendations from detection and yield outputs.

This document focuses on **evaluation metrics and performance** of the **Plant Disease Detection** module for use in literature survey and project reporting.

---

## 2. Dataset & Problem Formulation

| Item | Description |
|------|-------------|
| **Dataset** | PlantVillage Dataset |
| **Task** | Multi-class image classification (leaf image → disease/crop class) |
| **Total crops** | 14 (e.g., Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato) |
| **Total classes** | 38 (disease + healthy per crop) |
| **Input** | RGB leaf images, resized to **224×224** pixels |
| **Output** | Class label, confidence score, severity, crop type |

The problem is treated as a **supervised multi-class classification** with one label per image.

---

## 3. Model Architecture & Training Setup

| Parameter | Value |
|-----------|--------|
| **Model type** | Transfer learning (pre-trained CNN + custom classifier head) |
| **Backbone** | **MobileNetV2** (ImageNet pre-trained) |
| **Alternatives** | ResNet50, EfficientNetB0 (configurable) |
| **Input size** | 224 × 224 × 3 |
| **Optimizer** | Adam (learning rate 0.001) |
| **Loss** | Categorical cross-entropy |
| **Metrics** | Accuracy, Precision, Recall (Keras metrics) |
| **Data augmentation** | Rotation, shift, shear, zoom, horizontal flip |
| **Train/validation** | Split from dataset (e.g., 80/20 or with validation split) |

MobileNetV2 was chosen for a good trade-off between **accuracy and efficiency** (suitable for deployment and edge devices).

---

## 4. Evaluation Metrics — Definitions (Literature Survey)

Standard definitions used in the project and in literature:

- **Accuracy**  
  Proportion of correct predictions over all samples.  
  **Formula:** (TP + TN) / (TP + TN + FP + FN).  
  For multi-class: (number of correct predictions) / (total number of samples).

- **Precision**  
  Among predicted positives, proportion that are actually positive.  
  **Formula:** TP / (TP + FP).  
  For multi-class: usually **macro-** or **weighted-average** precision across classes.

- **Recall (Sensitivity)**  
  Among actual positives, proportion that are correctly predicted.  
  **Formula:** TP / (TP + FN).  
  For multi-class: usually **macro-** or **weighted-average** recall across classes.

- **F1-Score**  
  Harmonic mean of precision and recall.  
  **Formula:** F1 = 2 × (Precision × Recall) / (Precision + Recall).  
  Balances precision and recall; for multi-class, typically reported as macro or weighted average.

- **Train vs Test accuracy**  
  **Training accuracy:** performance on the data used to update weights.  
  **Test (validation) accuracy:** performance on held-out data (validation/test set), used to assess generalization and avoid overfitting.

These metrics are widely used in plant disease classification and crop monitoring literature for comparability.

---

## 5. Reported Performance (Plant Disease Detection)

Performance is reported on the **PlantVillage** setup with the **MobileNetV2**-based model. Values below are from the project’s evaluation (see `data/evaluation_metrics.json` and Model Metrics page).

### 5.1 Final Metrics (Summary Table)

| Metric | Value | Percentage |
|--------|--------|------------|
| **Training accuracy** | 0.92 | **92.00%** |
| **Test accuracy** | 0.88 | **88.00%** |
| **Precision** | 0.87 | **87.00%** |
| **Recall** | 0.86 | **86.00%** |
| **F1-score** | 0.865 | **86.50%** |

### 5.2 Narrative Summary (for Report / Literature Survey)

- The model achieves **88% test accuracy** on the PlantVillage-based evaluation, indicating good generalization to unseen leaf images.
- **Training accuracy** is **92%**; the gap between train and test accuracy (4 percentage points) suggests moderate generalization with no severe overfitting.
- **Precision** is **87%** and **recall** is **86%**, showing a balanced trade-off between false positives and false negatives across disease classes.
- **F1-score** is **86.5%**, consistent with the precision and recall values and suitable for decision support in agricultural applications.
- Overall, the system **meets or exceeds** the project’s internal thresholds (e.g., ≥85% accuracy, ≥80% precision, recall, and F1), making it suitable for academic evaluation and comparison with prior work in plant disease detection.

### 5.3 Validation Accuracy Over Epochs (Training Progress)

| Epoch | Train accuracy | Validation (test) accuracy |
|-------|----------------|-----------------------------|
| 1 | 45% | 52% |
| 2 | 62% | 65% |
| 3 | 71% | 72% |
| 4 | 78% | 76% |
| 5 | 83% | 80% |
| 6 | 86% | 82% |
| 7 | 89% | 84% |
| 8 | 90% | 85% |
| 9 | 91% | 86% |
| 10 | 92% | 88% |

Training and validation curves show steady improvement and convergence, with validation accuracy reaching **88%** by the end of the reported epochs.

---

## 6. Comparison with Project Thresholds

From the project configuration (`config.py`), the following minimum thresholds are set for the disease detection module:

| Metric | Minimum threshold | Achieved | Status |
|--------|--------------------|-----------|--------|
| Accuracy | 85% | 88% | ✓ Met |
| Precision | 80% | 87% | ✓ Met |
| Recall | 80% | 86% | ✓ Met |
| F1-score | 80% | 86.5% | ✓ Met |

All evaluation criteria for the plant disease detection module are satisfied.

---

## 7. Suitability for Literature Survey & Academic Use

- **Reproducibility:** Model (MobileNetV2), dataset (PlantVillage), input size (224×224), and metrics (accuracy, precision, recall, F1) are clearly specified.
- **Comparability:** Metrics align with common practice in plant disease classification papers (accuracy, precision, recall, F1 on test/validation set).
- **Deployment relevance:** MobileNetV2 supports potential deployment on resource-constrained or mobile platforms while maintaining strong performance (88% test accuracy, 86.5% F1).

You can cite this document and the reported numbers in your literature survey, methodology, and results sections. Update the values in `data/evaluation_metrics.json` (and in this document, if needed) when you re-train or re-evaluate the model so that the report always reflects your latest results.

---

## 8. References & Notes

- **Dataset:** PlantVillage (leaf image dataset for disease classification).
- **Model:** TensorFlow/Keras MobileNetV2 with transfer learning.
- **Metrics source:** Project evaluation pipeline and `data/evaluation_metrics.json`.
- **Visualization:** The Streamlit app’s **Model Metrics** page displays these metrics as bar and line charts.

For full system description, see the **About** page in the SSN web application and the project documentation.
