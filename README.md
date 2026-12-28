# ForestFireCaUSA — Palisades Fire Burned-Area Classification

Multi-sensor burned-area classification on the 20 m Palisades Fire dataset (`data/palisades_ml_aoi_samples_20m.csv`, 4,580 samples: 3,029 unburned, 1,551 burned) comparing **SVM**, **Random Forest**, **XGBoost**, **Extra Trees**, **CatBoost**, and **ANN (MLP)** across three feature blocks:

- **Optical (Sentinel-2):** `dNDVI`, `dNBR`, `dNDMI`
- **SAR (Sentinel-1):** `RBD_VV`, `RBD_VH`, `dRVI`
- **Combined (Optical + SAR):** all 6 features

## Pipeline

1. Stratified 80/20 train–test split (`random_state=42`, 3,664 train / 916 test)
2. 5-fold stratified CV `GridSearchCV(scoring="roc_auc")` on training data only
3. Out-of-fold CV decision-threshold tuning maximizing Burned `F1`
4. Single evaluation on the held-out test set
5. SHAP explainability (`TreeExplainer` for tree models on all 916 test samples; `KernelExplainer` for SVM and ANN on 200 test samples with 50 k-means background points)

## Repository Structure

```text
data/
  palisades_ml_aoi_samples_20m.csv   # Cleaned 20 m sample dataset
notebooks/
  SVM.ipynb                          # Optical, SAR, Combined SVM + SHAP
  RandomForest.ipynb                 # Optical, SAR, Combined RF + SHAP
  XGBOOST.ipynb                      # Optical, SAR, Combined XGBoost + SHAP
  ExtraTrees.ipynb                   # Optical, SAR, Combined Extra Trees + SHAP
  CatBoost.ipynb                     # Optical, SAR, Combined CatBoost + SHAP
  ANN.ipynb                          # Optical, SAR, Combined ANN (MLP) + SHAP
  Generate_Figures.ipynb             # Reproduces all publication-style figures
models/
  *.joblib                           # All 18 trained models (6 × 3 blocks)
  model_metadata.json                # Features, params, thresholds, and metrics
results/
  all_models_*.png                   # Combined ROC, importance, CM & SHAP grids
  roc_curves/                        # 18 standalone ROC curves
  confusion_matrices/                # 18 standalone confusion matrices
  shap_summary/                      # 18 standalone SHAP beeswarm plots
  feature_importance/                # 18 standalone SHAP bar charts
  heatmaps/                          # 18 standalone SHAP heatmaps
  decision_plots/                    # 18 standalone SHAP decision plots
results_summary.csv                  # Full metrics table (18 rows × 18 columns)
```

## Results Summary (916 Held-Out Test Samples)

| Model | Block | CV ROC-AUC | Threshold (`max F1`) | Test Accuracy | Balanced Acc | Burned F1 | Burned Recall | Test ROC-AUC | Top Feature (`SHAP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM** | Optical | 0.9591 | `-0.430` | 91.05% | 91.11% | 0.8735 | 0.91 | **0.9585** | `dNBR` |
| **SVM** | SAR | 0.9529 | `-0.380` | 88.97% | 88.75% | 0.8439 | 0.88 | **0.9553** | `dRVI` |
| **SVM** | Combined | 0.9688 | `-0.170` | **91.81%** | **92.47%** | **0.8865** | **0.95** | 0.9704 | `dNBR` |
| **Random Forest** | Optical | 0.9547 | `0.355` | **91.38%** | **91.51%** | **0.8783** | 0.92 | 0.9565 | `dNBR` |
| **Random Forest** | SAR | 0.9526 | `0.500` | **89.41%** | 88.77% | 0.8472 | 0.87 | 0.9541 | `dRVI` |
| **Random Forest** | Combined | 0.9709 | `0.465` | 91.70% | 91.68% | 0.8820 | 0.92 | 0.9701 | `dNBR` |
| **XGBoost** | Optical | 0.9545 | `0.415` | 91.05% | 90.95% | 0.8727 | 0.91 | 0.9553 | `dNBR` |
| **XGBoost** | SAR | 0.9533 | `0.390` | **89.41%** | **89.32%** | **0.8505** | **0.89** | 0.9523 | `dRVI` |
| **XGBoost** | Combined | 0.9717 | `0.430` | 91.70% | 91.68% | 0.8820 | 0.92 | 0.9699 | `dNBR` |
| **Extra Trees** | Optical | 0.9563 | `0.345` | 91.16% | 91.27% | 0.8752 | 0.92 | 0.9546 | `dNBR` |
| **Extra Trees** | SAR | **0.9542** | `0.400` | **89.41%** | 89.16% | 0.8496 | 0.88 | 0.9552 | `dRVI` |
| **Extra Trees** | Combined | **0.9725** | `0.445` | 91.59% | 91.68% | 0.8810 | 0.92 | **0.9712** | `dRVI` |
| **CatBoost** | Optical | 0.9560 | `0.410` | 91.27% | 91.04% | 0.8750 | 0.90 | 0.9551 | `dNBR` |
| **CatBoost** | SAR | 0.9539 | `0.385` | **89.41%** | 89.16% | 0.8496 | 0.88 | 0.9534 | `dRVI` |
| **CatBoost** | Combined | 0.9722 | `0.460` | 91.70% | 91.60% | 0.8816 | 0.91 | 0.9710 | `dRVI` |
| **ANN** | Optical | 0.9592 | `0.325` | 90.83% | 90.94% | 0.8708 | 0.91 | 0.9609 | `dNBR` |
| **ANN** | SAR | 0.9539 | `0.380` | 89.63% | 89.17% | 0.8513 | 0.88 | 0.9510 | `dRVI` |
| **ANN** | Combined | 0.9733 | `0.430` | 91.70% | 92.31% | 0.8848 | 0.94 | 0.9726 | `dNBR` |

## Key Figures

![ROC Curves — All 6 Models](results/all_models_roc_curves.png)
![Normalized SHAP Feature Importance — All 6 Models](results/all_models_feature_importance.png)

## Quick Start

```bash
uv sync
uv run jupyter notebook notebooks/
```
