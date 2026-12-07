# Brain Tumor Classification from MRI Images Using Convolutional Neural Networks (CNN)

> **Academic Research Prototype Disclaimer:** This repository contains an undergraduate/graduate machine-learning research prototype developed for experimental study and IEEE conference paper preparation. It is **not** a clinically validated medical device and must **never** be used for clinical diagnosis or patient management.

---

## 1. Project Title

**Brain Tumor Classification from MRI Images Using Convolutional Neural Networks (CNN)**

---

## 2. Introduction

Magnetic Resonance Imaging (MRI) is the standard non-invasive neuroimaging modality for evaluating intracranial neoplasms due to its high soft-tissue contrast. Visual interpretation of brain MRI slices across varying acquisition planes (axial, coronal, sagittal) and contrast protocols requires specialized neuroradiological expertise and is time-intensive. Deep Convolutional Neural Networks (CNNs) learn hierarchical spatial representations directly from pixel intensities, making them well-suited for automated multi-class brain MRI categorization in computer-aided research workflows.

This project implements, trains from scratch, evaluates, and interprets a custom 4-block CNN in TensorFlow/Keras to classify brain MRI slices into four categories: **Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**, with explicit cross-split duplicate auditing to prevent data leakage.

---

## 3. Problem Statement

Given a 2D brain MRI image $I$, learn a parametric mapping $f_\theta: \mathbb{R}^{224 \times 224 \times 3} \rightarrow \Delta^3$ that outputs a calibrated probability distribution over four mutually exclusive classes (`glioma`, `meningioma`, `notumor`, `pituitary`), while:

1. Avoiding benchmark inflation caused by identical or near-identical slices shared between training and testing folders in multi-source public MRI collections.
2. Keeping model complexity compact (~1.23M parameters) and training entirely from scratch without external pre-trained weights.
3. Providing visual post-hoc explanations via Gradient-weighted Class Activation Mapping (Grad-CAM).

---

## 4. Project Objectives

1. **Audit** the locally provided 7,200-image Brain Tumor MRI dataset for file integrity, dimensions, color modes, exact MD5 duplicates, and perceptual near-duplicates (`pHash` + normalized cross-correlation).
2. **Construct** a leakage-free preprocessing and `StratifiedGroupKFold` validation pipeline that preserves the official 1,600-image test set untouched while removing training copies that duplicate test slices.
3. **Design and train** a custom 4-block CNN (`32 -> 64 -> 128 -> 256` filters) from scratch with Batch Normalization, Spatial Dropout, Global Average Pooling, L2 weight decay, and class-weighted cross-entropy.
4. **Evaluate** the best checkpoint rigorously on the held-out official test set using accuracy, balanced accuracy, macro/weighted precision, recall, F1-score, Cohen's $\kappa$, Matthews Correlation Coefficient (MCC), confusion matrices, and one-vs-rest ROC/AUC curves.
5. **Interpret** predictions via Grad-CAM overlays and provide reproducible CLI entry points for inspection, training, evaluation, single-image inference, and explainability.

---

## 5. Dataset Description

The locally uploaded dataset (`dataset/`) follows the widely used 4-class Brain Tumor MRI benchmark compiled by Msoud Nickparvar, which aggregates slices from three public sources:

- **Figshare Brain Tumor Dataset** (Jun Cheng, 2015/2017): T1-weighted contrast-enhanced MRI slices covering glioma, meningioma, and pituitary tumors.
- **SARTAJ Dataset**: Multi-class brain MRI images.
- **Br35H (Brain Tumor Detection 2020)**: Normal (`notumor`) brain MRI slices.

The four target categories are:
- **Glioma (`0`)**: Intra-axial tumors arising from glial cells, typically exhibiting irregular infiltrative margins.
- **Meningioma (`1`)**: Extra-axial dural-based tumors, often well-circumscribed and homogeneously enhancing.
- **No Tumor (`2`)**: Normal brain parenchyma slices without space-occupying lesions.
- **Pituitary (`3`)**: Sellar/suprasellar lesions located in the pituitary fossa, frequently imaged in sagittal and coronal views.

---

## 6. Dataset Directory Structure

The uploaded dataset is preserved in-place without modification:

```text
dataset/
├── Training/
│   ├── glioma/        (1,400 JPEG images)
│   ├── meningioma/    (1,400 JPEG images)
│   ├── notumor/       (1,400 JPEG images)
│   └── pituitary/     (1,400 JPEG images)
└── Testing/
    ├── glioma/        (400 JPEG images)
    ├── meningioma/    (400 JPEG images)
    ├── notumor/       (400 JPEG images)
    └── pituitary/     (400 JPEG images)
```

---

## 7. Dataset Statistics & Duplicate Audit

All statistics below were computed directly by `python main.py --mode inspect` (full report in [`docs/Dataset_Analysis.md`](docs/Dataset_Analysis.md) and [`results/dataset_analysis/dataset_summary.json`](results/dataset_analysis/dataset_summary.json)):

### 7.1 Official Split Counts

| Class (Folder) | Label Index | Official Training | Official Testing | Total |
|---|---|---|---|---|
| Glioma (`glioma`) | 0 | 1400 | 400 | 1800 |
| Meningioma (`meningioma`) | 1 | 1400 | 400 | 1800 |
| No Tumor (`notumor`) | 2 | 1400 | 400 | 1800 |
| Pituitary (`pituitary`) | 3 | 1400 | 400 | 1800 |
| **Total** | — | **5600** | **1600** | **7200** |

### 7.2 Image Format, Color Mode & Resolution Findings

- **Corrupted / unreadable images:** `0` (all 7,200 files verified and decoded cleanly).
- **File extensions & decoded formats:** Extensions `{'.jpg': 7200}`; Pillow-decoded formats `{'JPEG': 7196, 'PNG': 4}` (4 `.jpg`-named files carry PNG-encoded streams and are decoded seamlessly).
- **Color modes:** `RGB` (`4129`), 8-bit grayscale `L` (`3067`), `RGBA` (`3`), palette `P` (`1`).
- **Unique dimensions:** `447` distinct resolutions; width `150–1375` px (mean `453.3` px), height `167–1446` px (mean `456.9` px).
- **Most frequent resolutions:** `512x512` (5014), `225x225` (338), `630x630` (90), `201x251` (57), `228x221` (51).

### 7.3 Exact & Near-Duplicate Audit (Data Leakage Discovery)

A two-stage audit was performed across all 7,200 images:
1. **Exact duplicates:** MD5 cryptographic hash of raw file bytes.
2. **Near-duplicates:** Candidate pairs with 64-bit DCT perceptual hash (`pHash`) Hamming distance $\le 8$ (`14853` pairs), verified by normalized cross-correlation ($\text{NCC} \ge 0.93$) on standardized $64 \times 64$ grayscale thumbnails (`7380` verified pairs).

| Audit Metric | Exact (MD5) | Verified Near-Duplicates (`pHash + NCC`) |
|---|---|---|
| Duplicate clusters ($>1$ image) | 153 | 1084 |
| Images belonging to duplicate clusters | 340 | 3906 |
| Clusters spanning `Training` and `Testing` | 0 | **564** |
| `Training` images duplicating a `Testing` image | 0 | **1619** |
| `Testing` images having a `Training` near-duplicate | 0 | **801** |
| Clusters with conflicting labels | 0 | 3 |

> **Key Scientific Finding:** While `0` byte-identical MD5 files cross between `Training` and `Testing`, **1619 training images** are resized or re-encoded near-duplicates of **801 testing images** (concentrated heavily in `notumor` and `pituitary`). Training on those images leaks test examples into the training set.

### 7.4 Final Leakage-Free Subset Counts

To prevent data leakage while keeping the benchmark's official 1,600-image `Testing` split intact:
- `1619` training images that near-duplicate any test image were excluded.
- `125` redundant exact duplicates inside `Training` were collapsed to a single copy.
- Remaining near-duplicate clusters were split with **`StratifiedGroupKFold`** (~15% validation) so near-identical slices never straddle `train` and `val`.

| Class | Train | Validation | Official Test | Excluded (Leakage / Dedup) |
|---|---|---|---|---|
| Glioma | 1070 | 178 | 400 | 152 |
| Meningioma | 1045 | 174 | 400 | 181 |
| No Tumor | 392 | 66 | 400 | 942 |
| Pituitary | 798 | 133 | 400 | 469 |
| **Total** | **3305** | **551** | **1600** | **1744** |

![Dataset Split Distribution](results/plots/dataset_split_distribution.png)

---

## 8. Preprocessing Methodology

Implemented in [`src/preprocessing.py`](src/preprocessing.py), shared identically across `train`, `val`, `test`, `predict`, and `gradcam`:

1. **RGB Conversion:** All images (`L`, `RGB`, `RGBA`, `P`) are decoded into 3-channel RGB tensors (`channels=3`) so single-channel grayscale slices replicate cleanly across channels.
2. **Spatial Resizing:** Anti-aliased bilinear interpolation to `224 x 224 x 3`.
3. **Intensity Normalization:** Pixel values are cast to `float32` and scaled by $1/255$ to $[0.0, 1.0]$.
4. **Class Weighting:** Because leakage removal leaves fewer `notumor` training slices (`392` vs. `1,070` `glioma`, max/min ratio `2.73`), balanced inverse-frequency class weights (Glioma: 0.772, Meningioma: 0.791, No Tumor: 2.108, Pituitary: 1.035) are applied to the training loss.
5. **Anatomy-Preserving Augmentation (Training Only):**
   - Horizontal flip (`True`): anatomically valid because cerebral hemispheres are approximately symmetric and tumor laterality is not part of the class definition. Vertical flips are intentionally omitted.
   - Random rotation: $\pm 10^\circ$ (`fill_value=0.0` black background).
   - Random zoom: $\pm 10\%$.
   - Width & height translation: $\pm 8\%$.
   - Random brightness ($\pm 10\%$) and contrast ($\pm 10\%$) jitter to simulate scanner intensity variability.

---

## 9. CNN Architecture

Implemented from scratch in [`src/model.py`](src/model.py) (detailed breakdown in [`docs/CNN_Architecture.md`](docs/CNN_Architecture.md)):

- **4 Convolutional Blocks (`32 -> 64 -> 128 -> 256` filters):** Block 1 applies one $3 \times 3$ convolution at full $224 \times 224$ resolution; Blocks 2–4 stack two $3 \times 3$ convolutions (effective $5 \times 5$ receptive field per pair with fewer parameters and extra non-linearity). Every convolution uses He-normal initialization, L2 weight decay ($10^{-4}$), `use_bias=False`, Batch Normalization, and ReLU, followed by $2 \times 2$ Max Pooling and `SpatialDropout2D(0.10)` in Blocks 2–4.
- **Classification Head:** `GlobalAveragePooling2D` ($14 \times 14 \times 256 \rightarrow 256$) $\rightarrow$ `Dense(256)` + Batch Normalization + ReLU + `Dropout(0.50)` $\rightarrow$ `Dense(4, activation="softmax")`.
- **Parameter Summary:** **1,233,380** total parameters (**1,231,012** trainable, **2,368** non-trainable BatchNorm moving statistics).

![CNN Architecture Diagram](results/plots/cnn_architecture.png)

### Layer-by-Layer Specification

| Layer | Type | Output Shape | Trainable Params | Non-Trainable Params |
|---|---|---|---|---|
| `mri_input` | `InputLayer` | `224x224x3` | 0 | 0 |
| `block1_1_conv` | `Conv2D` | `224x224x32` | 864 | 0 |
| `block1_1_bn` | `BatchNormalization` | `224x224x32` | 64 | 64 |
| `block1_1_relu` | `ReLU` | `224x224x32` | 0 | 0 |
| `block1_pool` | `MaxPooling2D` | `112x112x32` | 0 | 0 |
| `block2_1_conv` | `Conv2D` | `112x112x64` | 18,432 | 0 |
| `block2_1_bn` | `BatchNormalization` | `112x112x64` | 128 | 128 |
| `block2_1_relu` | `ReLU` | `112x112x64` | 0 | 0 |
| `block2_2_conv` | `Conv2D` | `112x112x64` | 36,864 | 0 |
| `block2_2_bn` | `BatchNormalization` | `112x112x64` | 128 | 128 |
| `block2_2_relu` | `ReLU` | `112x112x64` | 0 | 0 |
| `block2_pool` | `MaxPooling2D` | `56x56x64` | 0 | 0 |
| `block2_spatial_dropout` | `SpatialDropout2D` | `56x56x64` | 0 | 0 |
| `block3_1_conv` | `Conv2D` | `56x56x128` | 73,728 | 0 |
| `block3_1_bn` | `BatchNormalization` | `56x56x128` | 256 | 256 |
| `block3_1_relu` | `ReLU` | `56x56x128` | 0 | 0 |
| `block3_2_conv` | `Conv2D` | `56x56x128` | 147,456 | 0 |
| `block3_2_bn` | `BatchNormalization` | `56x56x128` | 256 | 256 |
| `block3_2_relu` | `ReLU` | `56x56x128` | 0 | 0 |
| `block3_pool` | `MaxPooling2D` | `28x28x128` | 0 | 0 |
| `block3_spatial_dropout` | `SpatialDropout2D` | `28x28x128` | 0 | 0 |
| `block4_1_conv` | `Conv2D` | `28x28x256` | 294,912 | 0 |
| `block4_1_bn` | `BatchNormalization` | `28x28x256` | 512 | 512 |
| `block4_1_relu` | `ReLU` | `28x28x256` | 0 | 0 |
| `block4_2_conv` | `Conv2D` | `28x28x256` | 589,824 | 0 |
| `block4_2_bn` | `BatchNormalization` | `28x28x256` | 512 | 512 |
| `block4_2_relu` | `ReLU` | `28x28x256` | 0 | 0 |
| `block4_pool` | `MaxPooling2D` | `14x14x256` | 0 | 0 |
| `block4_spatial_dropout` | `SpatialDropout2D` | `14x14x256` | 0 | 0 |
| `global_avg_pool` | `GlobalAveragePooling2D` | `256` | 0 | 0 |
| `fc1` | `Dense` | `256` | 65,536 | 0 |
| `fc1_bn` | `BatchNormalization` | `256` | 512 | 512 |
| `fc1_relu` | `ReLU` | `256` | 0 | 0 |
| `fc1_dropout` | `Dropout` | `256` | 0 | 0 |
| `predictions` | `Dense` | `4` | 1,028 | 0 |

---

## 10. CNN Architecture Diagram (Mermaid)

```mermaid
flowchart LR
    IN["Input MRI<br/>224 x 224 x 3"] --> B1["Block 1<br/>Conv3x3(32) + BN + ReLU<br/>MaxPool 2x2<br/>112 x 112 x 32"]
    B1 --> B2["Block 2<br/>2x [Conv3x3(64) + BN + ReLU]<br/>MaxPool 2x2 + SpatialDrop(0.1)<br/>56 x 56 x 64"]
    B2 --> B3["Block 3<br/>2x [Conv3x3(128) + BN + ReLU]<br/>MaxPool 2x2 + SpatialDrop(0.1)<br/>28 x 28 x 128"]
    B3 --> B4["Block 4<br/>2x [Conv3x3(256) + BN + ReLU]<br/>MaxPool 2x2 + SpatialDrop(0.1)<br/>14 x 14 x 256"]
    B4 --> GAP["Global Average Pooling<br/>256"]
    GAP --> FC["Dense(256) + BN + ReLU<br/>Dropout(0.5)"]
    FC --> OUT["Dense(4) + Softmax<br/>Glioma | Meningioma | No Tumor | Pituitary"]
```

---

## 11. End-to-End Training & Evaluation Pipeline (Mermaid)

```mermaid
flowchart TD
    A["Local Dataset (7,200 JPEGs)<br/>dataset/Training & dataset/Testing"] --> B["Integrity & Duplicate Audit<br/>Pillow Decode + MD5 + pHash + NCC"]
    B --> C["Leakage Removal & Dedup<br/>Remove 1,619 train-test overlaps<br/>& 125 exact train duplicates"]
    C --> D["StratifiedGroupKFold Split<br/>Train: 3,305 | Val: 551"]
    B --> E["Preserved Official Test Set<br/>Test: 1,600 images"]
    D --> F["tf.data Pipeline<br/>224x224 RGB, [0,1] Norm<br/>+ Training-Only MRI Augmentation"]
    F --> G["Custom 4-Block CNN (1.23M params)<br/>Adam + Class-Weighted Cross-Entropy<br/>EarlyStopping + ReduceLROnPlateau + ModelCheckpoint"]
    G --> H["Saved Best Model<br/>models/best_model.keras"]
    H --> I["Independent Test Evaluation<br/>Metrics, Confusion Matrix, OvR ROC/AUC"]
    H --> J["Single-Image CLI Inference & Grad-CAM<br/>block4_2_relu Activation Heatmaps"]
    E --> I
```

---

## 12. Model Training Methodology

Implemented in [`src/train.py`](src/train.py):

- **Loss Function:** `SparseCategoricalCrossentropy` weighted by inverse class frequencies to compensate for post-deduplication class imbalance.
- **Optimizer:** `Adam` ($\beta_1=0.9, \beta_2=0.999$) starting at `lr = 1e-3`.
- **Callbacks:**
  - `ModelCheckpoint`: saves `models/best_model.keras` whenever `val_loss` improves.
  - `ReduceLROnPlateau`: multiplies learning rate by `0.3` after `3` epochs without `val_loss` improvement (floor `1e-06`).
  - `EarlyStopping`: halts training after `8` non-improving epochs and restores the best weights.
  - `CSVLogger`: logs per-epoch metrics to [`logs/training_history.csv`](logs/training_history.csv).
- **Reproducibility:** Global seed `42` applied to Python `random`, NumPy, TensorFlow/Keras, `StratifiedGroupKFold`, and augmentation layers.

---

## 13. Hyperparameters

| Hyperparameter | Value |
|---|---|
| Input resolution | `224 x 224 x 3` |
| Batch size | `32` |
| Maximum epochs | `40` (completed: `21`, best epoch: `13`) |
| Initial learning rate | `0.001` (final LR: `2.70e-05`) |
| L2 weight decay | `0.0001` |
| Spatial dropout (Blocks 2–4) | `0.1` |
| Classifier head dropout | `0.5` |
| Dense bottleneck units | `256` |
| `ReduceLROnPlateau` (`factor`, `patience`) | `0.3`, `3` |
| `EarlyStopping` (`patience`) | `8` |
| Validation split fraction | `0.15` (`StratifiedGroupKFold`) |
| Class weights | Glioma: 0.772, Meningioma: 0.791, No Tumor: 2.108, Pituitary: 1.035 |
| Random seed | `42` |
| Training duration | `91.35` minutes (`5481.3` s) |

---

## 14. Evaluation Methodology

Implemented in [`src/evaluate.py`](src/evaluate.py):

- Reloads `models/best_model.keras` from disk and verifies exact output consistency.
- Evaluates strictly on the **1,600 official `dataset/Testing` images** recorded in `results/data_splits.csv` with deterministic preprocessing (no augmentation).
- Computes overall accuracy, balanced accuracy, macro/weighted precision, recall, and F1-score, Cohen's $\kappa$, Matthews Correlation Coefficient (MCC), multi-class log loss, raw and row-normalized confusion matrices, and one-vs-rest ROC curves with per-class and macro/micro AUC.
- Reports a **leakage subgroup breakdown** comparing test images that originally had a near-duplicate in `Training` (removed prior to training) vs. test images without any `Training` near-duplicate.

---

## 15. Actual Experimental Results

All values below are generated from actual model predictions on the 1,600 official test images ([`results/metrics.json`](results/metrics.json), [`results/classification_report.csv`](results/classification_report.csv), [`docs/Experimental_Results.md`](docs/Experimental_Results.md)):

### 15.1 Summary Metrics

| Metric | Value |
|---|---|
| **Best Validation Accuracy (Epoch 13)** | **0.7514** (75.14%) |
| **Best Validation Loss (Epoch 13)** | **0.7961** |
| **Test Accuracy (1,600 images)** | **0.7006** (70.06%) |
| Balanced Accuracy | 0.7006 |
| Macro Precision | 0.7422 |
| Macro Recall | 0.7006 |
| Macro F1-Score | 0.6653 |
| Weighted Precision / Recall / F1 | 0.7422 / 0.7006 / 0.6653 |
| One-vs-Rest Macro ROC-AUC | 0.9157 |
| Micro-Average ROC-AUC | 0.8949 |
| Cohen's $\kappa$ | 0.6008 |
| Matthews Correlation Coefficient (MCC) | 0.6298 |
| Multi-class Log Loss | 1.0901 |
| Misclassified Test Images | 479 / 1600 |

### 15.2 Per-Class Classification Report & ROC-AUC

| Class | Precision | Recall | F1-Score | OvR ROC-AUC | Support |
|---|---|---|---|---|---|
| Glioma | 0.8667 | 0.6500 | 0.7429 | 0.8779 | 400 |
| Meningioma | 0.7851 | 0.2375 | 0.3647 | 0.8493 | 400 |
| No Tumor | 0.7230 | 0.9200 | 0.8097 | 0.9517 | 400 |
| Pituitary | 0.5940 | 0.9950 | 0.7439 | 0.9839 | 400 |
| macro avg | 0.7422 | 0.7006 | 0.6653 | 0.9157 | 1600 |
| weighted avg | 0.7422 | 0.7006 | 0.6653 | — | 1600 |

### 15.3 Leakage Subgroup Analysis on the Official Test Set

| Official Test Subgroup | Count | Test Accuracy |
|---|---|---|
| Test slices that originally had a near-duplicate in `Training` *(training copies removed)* | 801 | 0.7715 |
| Test slices with no near-duplicate in `Training` | 799 | 0.6295 |

### 15.4 Empirical Error Analysis (IEEE Discussion Notes)

1. **Strong Discriminative Ranking vs. Decision-Threshold Shift:** The model achieves a **0.9157 macro One-vs-Rest ROC-AUC** (`0.9839` Pituitary, `0.9517` No Tumor, `0.8779` Glioma, `0.8493` Meningioma), demonstrating strong class-ranking separability even without transfer learning or train-test duplicate leakage. However, argmax `Meningioma` recall is lower (`0.2375` at `0.7851` precision) because removing 942 cross-split `No Tumor` near-duplicates triggered inverse-frequency class weighting (`2.108` on `No Tumor` vs. `0.791` on `Meningioma`), shifting argmax operating thresholds on the uniform `400`-per-class test prior toward `Pituitary` (`0.9950` recall) and `No Tumor` (`0.9200` recall).
2. **Cross-Repository Domain Shift:** High-confidence `Glioma`/`Meningioma -> No Tumor` errors occur predominantly on bright-skull axial slices whose global contrast matches the Br35H `No Tumor` subset, whereas `Meningioma -> Pituitary` confusions occur on dark-background T1 coronal/sagittal slices shared across the Figshare tumor classes.
3. **Impact of Deduplication:** Test slices that originally had near-duplicates in `Training` (mostly canonical `No Tumor` and `Pituitary` views) still achieve `0.7715` accuracy even after all `1,619` matching training copies were removed, whereas harder heterogeneous slices without duplicates achieve `0.6295` — explaining why naive non-deduplicated evaluations in literature routinely report $>97\%$ accuracy on this benchmark.

### 15.5 Training Curves & ROC Curves

![Training Accuracy](results/plots/training_accuracy.png)
![Training Loss](results/plots/training_loss.png)
![One-vs-Rest ROC Curves](results/plots/roc_curves.png)

---

## 16. Confusion Matrix

| True \ Predicted | Glioma | Meningioma | No Tumor | Pituitary |
|---|---|---|---|---|
| **Glioma** | 260 | 26 | 55 | 59 |
| **Meningioma** | 26 | 95 | 86 | 193 |
| **No Tumor** | 12 | 0 | 368 | 20 |
| **Pituitary** | 2 | 0 | 0 | 398 |

![Confusion Matrix](results/confusion_matrix.png)
![Normalized Confusion Matrix](results/plots/confusion_matrix_normalized.png)

---

## 17. Sample Predictions

Stratified correct test predictions and the highest-confidence misclassifications are saved automatically:

![Correct Predictions](results/sample_predictions/correct_predictions.png)
![Incorrect Predictions](results/sample_predictions/incorrect_predictions.png)

---

## 18. Grad-CAM Explainability

Implemented in [`src/gradcam.py`](src/gradcam.py), Grad-CAM computes the gradient of the predicted pre-softmax class logit $y^c$ with respect to the spatial activation maps $A^k \in \mathbb{R}^{28 \times 28}$ of the final convolutional ReLU layer (`block4_2_relu`):

$$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

Using pre-softmax logits avoids gradient vanishing when softmax confidence approaches $1.0$. The resulting $28 \times 28$ saliency map is bicubically upsampled to $224 \times 224$ and alpha-blended onto the MRI slice.

![Grad-CAM Gallery](results/gradcam/gradcam_gallery.png)

> **Interpretability Caveat:** Grad-CAM heatmaps highlight coarse spatial regions ($28 \times 28$ grid) that influenced the CNN's classification score. They are **not** tumor segmentation masks, may occasionally attend to surrounding anatomical landmarks (e.g., skull base/sphenoid sinus in pituitary views or ventricular symmetry in normal slices), and do **not** establish clinical validity.

---

## 19. Installation Instructions

Requires **Python 3.10–3.12** (tested with Python 3.11 on macOS Apple Silicon):

```bash
# 1. Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 20. Execution Commands

All workflows are accessible through `main.py` (and standalone scripts in `src/`):

```bash
# Inspect dataset, audit duplicates, and generate dataset figures/docs
python main.py --mode inspect

# Train the custom CNN (full experiment)
python main.py --mode train

# Fast end-to-end smoke test (writes isolated outputs to smoke_test/, never overwrites results/)
python main.py --mode train --smoke

# Evaluate the saved best model on the 1,600 official test images
python main.py --mode evaluate

# Predict a single MRI image (via main.py or src/predict.py)
python main.py --mode predict --image dataset/Testing/glioma/Te-gl_1.jpg
python src/predict.py --image dataset/Testing/glioma/Te-gl_1.jpg

# Generate Grad-CAM for a single MRI image or build the test-set Grad-CAM gallery
python main.py --mode gradcam --image dataset/Testing/meningioma/Te-me_1.jpg
python main.py --mode gradcam
```

Configurable flags (`--epochs`, `--batch-size`, `--lr`, `--image-size`, `--seed`, `--dataset-dir`, `--output-dir`, `--no-leakage-control`) are documented via `python main.py --help`.

---

## 21. Project Directory Structure

```text
ml-project/
├── dataset/                              # Local uploaded Brain Tumor MRI dataset (untouched)
│   ├── Training/                         # glioma, meningioma, notumor, pituitary (5,600 images)
│   └── Testing/                          # glioma, meningioma, notumor, pituitary (1,600 images)
├── src/
│   ├── __init__.py
│   ├── config.py                         # Dataclass configuration & path resolution
│   ├── data.py                           # Dataset discovery, MD5/pHash+NCC audit, StratifiedGroupKFold
│   ├── dataset_report.py                 # Dataset statistics, plots, and docs/Dataset_Analysis.md
│   ├── preprocessing.py                  # Unified 224x224 RGB preprocessing & MRI augmentation
│   ├── model.py                          # Custom 4-block CNN architecture & model loader
│   ├── architecture.py                   # Layer parameter tables, block diagram & docs/CNN_Architecture.md
│   ├── train.py                          # Class-weighted training pipeline & callbacks
│   ├── evaluate.py                       # Test-set metrics, ROC/AUC, confusion matrix & error gallery
│   ├── predict.py                        # CLI single-image inference with ranked probabilities
│   ├── gradcam.py                        # Logit-based Grad-CAM heatmaps & test gallery
│   └── utils.py                          # Seeding, logging, JSON I/O, 300-DPI PNG/PDF plotting
├── models/
│   ├── best_model.keras                  # Best checkpoint selected by validation loss
│   └── model_config.json                 # Serialized model & training configuration
├── results/
│   ├── plots/                            # High-res 300-DPI PNG + vector PDF figures (IEEE-ready)
│   ├── dataset_analysis/                 # image_audit.csv, duplicate_pairs.csv, dataset_summary.json
│   ├── sample_predictions/               # correct_predictions.png/pdf & incorrect_predictions.png/pdf
│   ├── gradcam/                          # gradcam_gallery.png/pdf & single-image Grad-CAM outputs
│   ├── confusion_matrix.png              # Test confusion matrix (plus .pdf & .csv)
│   ├── classification_report.csv         # Per-class precision, recall, F1, support (plus .json)
│   ├── metrics.json                      # Complete evaluation metrics (plus .csv)
│   ├── test_predictions.csv              # Per-image test probabilities & predictions
│   ├── data_splits.csv                   # Exact train/val/test/excluded manifest for all 7,200 files
│   └── experiment_metadata.json          # Full provenance, environment, timing & hyperparameters
├── logs/
│   └── training_history.csv              # Per-epoch loss, accuracy, val_loss, val_accuracy, lr
├── notebooks/
│   └── exploratory_analysis.ipynb        # Executable EDA, duplicate audit & augmentation notebook
├── docs/
│   ├── Dataset_Analysis.md               # Auto-generated dataset & leakage audit report
│   ├── CNN_Architecture.md               # Auto-generated CNN layer & parameter documentation
│   └── Experimental_Results.md           # Auto-generated test evaluation report
├── requirements.txt
├── README.md
├── .gitignore
└── main.py                               # Unified CLI entry point
```

---

## 22. Limitations

1. **Absence of Patient-Level Metadata:** The public benchmark provides 2D slices without subject/patient IDs. Although `pHash + NCC` clustering removes identical and near-identical slices across splits, distant slices from the same 3D volume could still appear in separate splits.
2. **Source-Domain Shortcut Risk:** Because the benchmark merges three repositories (Figshare, SARTAJ, Br35H) with differing native resolutions and contrast distributions (particularly in `notumor`), a 2D CNN may partially exploit acquisition characteristics alongside pathology.
3. **2D Slice Context Only:** Volumetric 3D tumor extent, multi-parametric sequences (T1, T1c, T2, FLAIR), and clinical metadata (patient age, neurological presentation) are unavailable.
4. **Coarse Grad-CAM Resolution:** `block4_2_relu` operates at $28 \times 28$ spatial resolution, offering coarse localization rather than voxel-accurate tumor boundaries.
5. **Non-Clinical Prototype:** No external multi-center hospital validation, calibration study, or regulatory clearance has been performed.

---

## 23. Future Improvements

1. **Patient-Stratified 3D / Multi-Sequence Evaluation:** Evaluate on volumetric NIfTI benchmarks with patient IDs and multi-modal MRI sequences (e.g., BraTS) alongside institutional external validation cohorts.
2. **Comparative Baselines & Ablations:** Benchmark the custom CNN against transfer-learning backbones (ResNet-50, DenseNet-121, ConvNeXt, Vision Transformers) under identical leakage-controlled splits.
3. **Probability Calibration & Uncertainty Estimation:** Add temperature scaling, Monte Carlo Dropout, or deep ensembles so uncertain slices can be flagged for human review.
4. **Brain-Extraction Preprocessing:** Incorporate skull-stripping and N4 bias-field correction to reduce scanner-specific background artifacts.

---

## 24. References and Dataset Attribution

1. **Dataset (Primary Benchmark):** M. Nickparvar, *Brain Tumor MRI Dataset*, Kaggle, 2021. DOI: `10.34740/KAGGLE/DSV/2645886`. Aggregates:
   - J. Cheng *et al.*, "Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition," *PLOS ONE*, vol. 10, no. 10, e0140381, 2015 (Figshare Brain Tumor Dataset).
   - S. Bhuvaji *et al.*, *Brain Tumor Classification (MRI)* (SARTAJ Dataset), Kaggle, 2020. DOI: `10.34740/KAGGLE/DSV/1183165`.
   - A. Hamada, *Br35H :: Brain Tumor Detection 2020*, Kaggle, 2020.
2. **Grad-CAM:** R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618–626.
3. **Batch Normalization:** S. Ioffe and C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 448–456.
4. **He Initialization:** K. He, X. Zhang, S. Ren, and J. Sun, "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2015, pp. 1026–1034.
5. **Adam Optimizer:** D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015.
6. **Dropout:** N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting," *J. Mach. Learn. Res.*, vol. 15, pp. 1929–1958, 2014.
