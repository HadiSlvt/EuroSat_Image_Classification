# EuroSat Image Classification with CNN, Inception/ResNet Variants, SENet, SqueezeNet, and ONNX Deployment

This repository presents an end-to-end deep learning workflow for **satellite image classification** using the **EuroSat dataset**. Multiple convolutional neural network architectures are implemented, trained, and evaluated under a consistent experimental protocol, including a baseline CNN, tuned CNN, Inception-inspired architecture, ResNet-inspired model, SE-ResNet (SENet), and a SqueezeNet-style lightweight network. The best-performing model is additionally exported to **ONNX** and evaluated using an **ONNX Runtime** inference pipeline to assess cross-framework consistency and deployment feasibility.

---

## Dataset

The project uses the **EuroSat** dataset, consisting of **27,000 RGB satellite images** collected from Sentinel-2 and grouped into **10 land-use / land-cover classes**. All images are **64×64 pixels** and belong to the following categories:

- AnnualCrop  
- Forest  
- HerbaceousVegetation  
- Highway  
- Industrial  
- Pasture  
- PermanentCrop  
- Residential  
- River  
- SeaLake  

**Dataset source (Kaggle):**  
https://www.kaggle.com/datasets/apollo2506/eurosat-dataset

---

## Methodology Overview

### Preprocessing
- Pixel normalization to `[0, 1]`
- Stratified train/validation/test split to preserve class balance
- Efficient input pipelines using caching and prefetching

### Training Strategy
- Optimizer: **Adam**
- Loss: **Sparse Categorical Cross-Entropy**
- Callbacks: early stopping and learning-rate reduction on plateau
- Best checkpoint selection based on validation performance

---

## Implemented Architectures

- **Baseline CNN:** Standard convolutional blocks with batch normalization and dropout regularization.  
- **Tuned CNN:** Hyperparameter optimization using Keras Tuner (e.g., depth, dropout rate, initial filter size).  
- **Inception-Inspired Model (Best):** Multi-branch feature extraction with reduction blocks and global pooling.  
- **ResNet-Inspired Model:** Residual shortcut connections to stabilize optimization in deeper networks.  
- **SE-ResNet (SENet):** Channel-wise attention via Squeeze-and-Excitation blocks to adaptively reweight features.  
- **SqueezeNet-Inspired Model:** Lightweight Fire modules for parameter efficiency while maintaining usable performance.  

---

## Results Summary

The **Inception-inspired architecture** achieved the strongest generalization performance and is selected as the final model.

| Model | Test Accuracy (%) |
|------|-------------------:|
| Baseline CNN | 94.02 |
| Tuned CNN | 94.30 |
| **Inception-inspired (Best)** | **94.69** |
| ResNet-inspired | 94.37 |
| SE-ResNet | 93.56 |
| SqueezeNet-inspired | 87.98 |

---

## Best Model Visualizations

This repository supports inline visualization of the best model's behavior and test performance. 

### Accuracy Curve
<div align="center"> <img src="assets/best_model_accuracy.png" alt="Training and Validation Accuracy" width="600"/> <p><b>Figure 1:</b> Training and Validation Accuracy of the Best Model</p> </div>

### Loss Curve
<div align="center"> <img src="assets/best_model_loss.png" alt="Training and Validation Loss" width="600"/> <p><b>Figure 2:</b> Training and Validation Loss of the Best Model</p> </div>

### Confusion Matrix
<div align="center"> <img src="assets/best_model_confusion_matrix.png" alt="Confusion Matrix" width="800"/> <p><b>Figure 3:</b> Confusion Matrix of the Best Model</p> </div>

---

## ONNX Export and Inference Evaluation

The best model is exported to **ONNX format** and evaluated using **ONNX Runtime** to validate inference consistency across frameworks.

- TensorFlow test accuracy: **94.69%**
- ONNX Runtime test accuracy: **94.05%**

A minor reduction is expected due to floating-point numerical differences and conversion graph transformations.

---

## Running the Notebook

### Requirements
- Python 3.9+
- TensorFlow / Keras
- NumPy, Matplotlib, scikit-learn
- onnx, onnxruntime (for export and evaluation)

## Key Contributions

- Systematic benchmarking of multiple CNN architectures on EuroSat.
- Implementation of Inception/ResNet variants and attention-augmented SENet.
- Lightweight deployment-aware design via SqueezeNet-style architecture.
- Cross-framework deployment through ONNX conversion and ONNX Runtime validation.

---
**Course:** Deep Learning    
**University:** Amirkabir University of Technology    
**Semester:** Fall 2025    
**Author:** Hadi Salavati
