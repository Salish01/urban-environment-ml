# Urban Environment Classification and Temperature Prediction

A machine learning project by Wenjun Teng. A CNN classifies synthetic aerial-style images, an MLP predicts land surface temperature from environmental features, and PCA visualizes the numerical inputs.

The dataset contains **360 synthetic samples**, not real satellite imagery or environmental measurements. The results describe this dataset only.

## Methods

| Part | Analysis |
| --- | --- |
| 1 | Image inspection, descriptive statistics, distributions and correlations |
| 2 | CNN classification: Urban, Vegetation and Mixed |
| 3 | MLP temperature prediction, compared with linear regression |
| 4 | Link images and environmental records by `image_id`; compare category means and model errors |
| 5 | PCA of the five standardized numerical predictors |

The five predictors are vegetation index, impervious surface fraction, building density, elevation and population density. The numerical models exclude image IDs and category labels.

Both tasks use the same stratified split: **216 training, 72 validation and 72 test records** (60% / 20% / 20%), with seed 42. Standardization and PCA are fitted on training records only. Validation loss selects the model and checkpoint; the selected model is then evaluated on the held-out test set.

## Results

The selected CNN uses two convolutional blocks (16 and 32 channels) and a 32-unit dense hidden layer. It classified **72/72 test images correctly**, with macro F1 = **1.00**. The synthetic patterns are easy to distinguish; performance on real imagery has not been evaluated.

![CNN loss curves and test confusion matrix](docs/images/cnn_results.png)

The selected MLP has architecture **5 → 32 → 16 → 1**. Both regressors use the same five inputs and the same 72 test records.

| Model | MSE (°C²) | RMSE (°C) | MAE (°C) | R² |
| --- | ---: | ---: | ---: | ---: |
| MLP | 1.7684 | 1.3298 | 1.0829 | 0.9044 |
| Linear regression | 1.7542 | 1.3244 | 1.0455 | 0.9052 |

Linear regression performed slightly better on this split. The RMSE difference was only **0.0054 °C**; one split does not establish that either model is generally superior.

![Actual versus predicted test temperatures](docs/images/temperature_predictions.png)

Across all 360 records, the mean urban temperature was **31.11 °C**, compared with **21.84 °C** for vegetation and **26.10 °C** for mixed environments. These are descriptive patterns in simulated data, not estimates of a real urban heat effect.

![Environmental means by known image category](docs/images/category_means.png)

PC1 and PC2 explain **95.34% of standardized training-input variance**. PC1 mainly contrasts vegetation with built-environment features; PC2 mainly represents elevation. PCA is a separate exploratory analysis and does not supply inputs to the MLP. Explained variance is not prediction accuracy.

![PCA explained variance and training projections](docs/images/pca.png)

## Run locally

The recorded run used **Python 3.14** and CPU PyTorch. Dependency versions are pinned in [requirements.txt](requirements.txt). CUDA is used automatically when available; results can vary across devices and library versions.

### 1. Prepare the data

Extract the original dataset archive (`P2_datasets.zip`), then copy the **contents** of `P2_datasets/` into a folder named `data/` beside `urban_environment_ml.py`.

| Required local path | Contents |
| --- | --- |
| `data/environmental_data.csv` | 360 environmental records |
| `data/satellite_images/urban/` | 120 PNG images |
| `data/satellite_images/vegetation/` | 120 PNG images |
| `data/satellite_images/mixed/` | 120 PNG images |

The original dataset is not bundled in this repository. Reproducing the analysis requires the source files listed above; the figures, report and presentation show results from the recorded run.

### 2. Install and run

In PowerShell, from the project folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe urban_environment_ml.py
```

This runs all five parts in order and saves figures, tables, the split manifest and model files under `outputs/`.

For a PyCharm project, select the `.venv` interpreter and run `urban_environment_ml.py` without arguments.

Optional commands, after setting up the environment:

```powershell
# Run one part; keep the order when starting from a clean checkout
.\.venv\Scripts\python.exe urban_environment_ml.py --part 2

# After a full run, print the five report tables without retraining
.\.venv\Scripts\python.exe urban_environment_ml.py --tables

# Save figures and also open plot windows
.\.venv\Scripts\python.exe urban_environment_ml.py --show
```

Part 3 requires the split saved by Part 2. Part 4 requires the CNN and regression outputs; Part 5 requires the saved split and regression scaler. Running the full program first satisfies these dependencies.

## Files

| File | Purpose |
| --- | --- |
| [urban_environment_ml.py](urban_environment_ml.py) | Complete analysis and training program |
| [requirements.txt](requirements.txt) | Python dependencies |
| [docs/urban_environment_ml_report.docx](docs/urban_environment_ml_report.docx) | Written project report |
| [docs/urban_environment_ml_presentation.pptx](docs/urban_environment_ml_presentation.pptx) | Nine-slide presentation |
| `docs/images/` | Selected figures shown above |

Raw data, generated outputs, trained weights, virtual environments and IDE settings stay local and are excluded by `.gitignore`.
