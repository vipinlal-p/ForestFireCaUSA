# ForestFireCaUSA — Palisades Fire Burned-Area Classification

Multi-sensor burned-area classification on the 20 m Palisades Fire dataset (`data/palisades_ml_aoi_samples_20m.csv`, 4,580 samples: 3,029 unburned, 1,551 burned) comparing **SVM**, **Random Forest**, **XGBoost**, **Extra Trees**, **CatBoost**, and **ANN (MLP)** across three feature blocks:

- **Optical (Sentinel-2):** `dNDVI`, `dNBR`, `dNDMI`
- **SAR (Sentinel-1):** `RBD_VV`, `RBD_VH`, `dRVI`
- **Combined (Optical + SAR):** all 6 features

## Pipeline (Active: 70/30 Split)

1. Stratified **70/30** train–test split (`random_state=42`, 3,206 train / 1,374 test: 909 unburned, 465 burned)
2. 5-fold stratified CV `GridSearchCV(scoring="roc_auc")` on training data only
3. Out-of-fold CV decision-threshold tuning maximizing Burned `F1`
4. Single evaluation on the held-out test set
5. SHAP explainability (`TreeExplainer` for tree models on all 1,374 test samples; `KernelExplainer` for SVM and ANN on 200 test samples with 50 k-means background points)

*(Previous 80/20 outputs and models are archived in `results/80-20 splitting/` and `models/80-20 splitting/`.)*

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
  *.joblib                           # All 18 trained models (70/30 split)
  model_metadata.json                # Features, params, thresholds, and metrics
  80-20 splitting/                   # Archived 80/20 models and metadata
results/
  all_models_*.png                   # Combined 6-model ROC, importance, CM & SHAP grids
  roc_curves/                        # 18 standalone ROC curves
  confusion_matrices/                # 18 standalone confusion matrices
  shap_summary/                      # 18 standalone SHAP beeswarm plots
  feature_importance/                # 18 standalone SHAP bar charts
  heatmaps/                          # 18 standalone SHAP heatmaps
  decision_plots/                    # 18 standalone SHAP decision plots
  80-20 splitting/                   # Archived 80/20 plots and results_summary.csv
results_summary.csv                  # Full 70/30 metrics table (18 rows × 18 columns)
```

## Results Summary (70/30 Split — 1,374 Held-Out Test Samples)

| Model | Block | CV ROC-AUC | Threshold (`max F1`) | Test Accuracy | Balanced Acc | Burned F1 | Burned Recall | Test ROC-AUC | Top Feature (`SHAP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM** | Optical | 0.9596 | `-0.340` | 91.48% | 91.25% | 0.8780 | 0.91 | 0.9572 | `dNBR` |
| **SVM** | SAR | 0.9530 | `-0.430` | 89.74% | 89.46% | 0.8539 | 0.89 | 0.9531 | `dRVI` |
| **SVM** | Combined | 0.9709 | `-0.240` | **92.50%** | 92.71% | **0.8939** | 0.93 | 0.9711 | `dNBR` |
| **Random Forest** | Optical | 0.9559 | `0.340` | 91.27% | 91.35% | 0.8765 | 0.92 | 0.9538 | `dNBR` |
| **Random Forest** | SAR | 0.9527 | `0.545` | **90.03%** | 88.95% | 0.8532 | 0.86 | 0.9543 | `dRVI` |
| **Random Forest** | Combined | 0.9710 | `0.505` | 91.85% | 91.48% | 0.8824 | 0.90 | 0.9699 | `dNBR` |
| **XGBoost** | Optical | 0.9555 | `0.430` | 91.27% | 90.77% | 0.8737 | 0.89 | 0.9528 | `dNBR` |
| **XGBoost** | SAR | 0.9528 | `0.435` | 89.88% | 89.31% | 0.8541 | 0.88 | 0.9526 | `dRVI` |
| **XGBoost** | Combined | 0.9713 | `0.385` | 92.07% | 92.22% | 0.8877 | 0.93 | 0.9708 | `dNBR` |
| **Extra Trees** | Optical | 0.9572 | `0.315` | 91.41% | 91.57% | 0.8789 | 0.92 | 0.9526 | `dNBR` |
| **Extra Trees** | SAR | 0.9548 | `0.505` | **90.03%** | 89.05% | 0.8538 | 0.86 | **0.9548** | `dRVI` |
| **Extra Trees** | Combined | 0.9726 | `0.405` | 91.85% | 91.74% | 0.8836 | 0.91 | 0.9698 | `dRVI` |
| **CatBoost** | Optical | 0.9576 | `0.375` | **91.70%** | 91.58% | **0.8815** | 0.91 | 0.9537 | `dNBR` |
| **CatBoost** | SAR | 0.9540 | `0.465` | 89.81% | 88.99% | 0.8517 | 0.86 | 0.9523 | `dRVI` |
| **CatBoost** | Combined | 0.9725 | `0.450` | 92.07% | 91.85% | 0.8861 | 0.91 | **0.9731** | `RBD_VH` |
| **ANN** | Optical | 0.9598 | `0.340` | **91.70%** | 91.58% | **0.8815** | 0.91 | **0.9590** | `dNBR` |
| **ANN** | SAR | 0.9539 | `0.345` | 89.96% | 89.47% | **0.8556** | 0.88 | 0.9517 | `dRVI` |
| **ANN** | Combined | 0.9737 | `0.480` | 91.56% | 91.41% | 0.8794 | 0.91 | 0.9709 | `RBD_VH` |

## Key Figures

![ROC Curves — All 6 Models](results/70-30%20splitting/all_models_roc_curves.png)
![Normalized SHAP Feature Importance — All 6 Models](results/70-30%20splitting/all_models_feature_importance.png)

## Quick Start

```bash
uv sync
uv run jupyter notebook notebooks/
```
