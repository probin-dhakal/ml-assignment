# Brain Tumor Classification from MRI Images Using a Custom Convolutional Neural Network Under Cross-Split Near-Duplicate Auditing

**Author Name**  
*Department of Computer Science and Engineering, University / Institution Name, City, Country*  
*Email: author@university.edu*

---

## Abstract

Automated multi-class brain tumor classification from Magnetic Resonance Imaging (MRI) slices is widely studied on public composite benchmarks; however, cross-split near-duplicate images arising from multi-repository aggregation are rarely audited prior to training. In this study, we investigate four-class brain MRI classification (*Glioma*, *Meningioma*, *No Tumor*, and *Pituitary*) on a 7,200-image benchmark using a compact custom Convolutional Neural Network (CNN) trained entirely from scratch, paired with a two-stage duplicate and data-leakage audit. Using 64-bit Discrete Cosine Transform perceptual hashing ($\text{pHash}$ Hamming distance $\le 8$) verified by normalized cross-correlation ($\text{NCC} \ge 0.93$) on $64 \times 64$ grayscale thumbnails, we find that although zero byte-identical files cross the official `Training` and `Testing` folders, 1,619 training images are resized or re-encoded near-duplicates of 801 official test images (50.06% of the test set, including 93.50% of *No Tumor* test slices). Preserving all 1,600 official test images untouched, we remove all 1,619 cross-split overlapping training slices and 125 intra-training exact duplicates, partition the remaining 3,856 slices via `StratifiedGroupKFold` (3,305 train, 551 validation), and train a 1.23M-parameter four-block custom CNN with Batch Normalization, Spatial Dropout, Global Average Pooling, anatomy-preserving augmentation, and inverse-frequency class weights. On the independent 1,600-image test set, the model achieves 70.06% overall accuracy, 0.7422 macro precision, 0.6653 macro F1-score, 0.6298 Matthews correlation coefficient, and a macro One-vs-Rest ROC-AUC of 0.9157 (0.9839 *Pituitary*, 0.9517 *No Tumor*, 0.8779 *Glioma*, 0.8493 *Meningioma*). Subgroup evaluation, confusion patterns, and logit-based Grad-CAM visualizations explain both the discriminative ranking capability of the from-scratch CNN and the decision-threshold shift induced by post-deduplication class weighting across heterogeneous source domains.

**Index Terms—** Brain tumor classification, convolutional neural network, magnetic resonance imaging, data leakage, perceptual hashing, Grad-CAM, medical image analysis.

---

## I. Introduction

Magnetic Resonance Imaging (MRI) provides high soft-tissue contrast without ionizing radiation, making it the primary neuroimaging modality for assessing intracranial neoplasms. Differentiating primary intra-axial glial tumors (*gliomas*), extra-axial dural lesions (*meningiomas*), sellar lesions (*pituitary adenomas*), and tumor-free parenchyma across axial, coronal, and sagittal slices requires expert radiological interpretation. Consequently, deep Convolutional Neural Networks (CNNs) have been extensively studied as decision-support prototypes capable of learning hierarchical spatial features directly from 2D MRI slices [2], [5].

Large-scale public 2D MRI benchmarks frequently combine multiple open repositories to achieve balanced multi-class sample counts. A prominent example is the 7,200-image four-class Brain Tumor MRI benchmark compiled by Nickparvar [1], which merges slices from the Figshare T1-weighted contrast-enhanced tumor collection [2], the SARTAJ multi-class MRI collection [3], and the Br35H brain tumor detection dataset [4]. When images from overlapping upstream sources are re-encoded, cropped, or resized before splitting into `Training` and `Testing` folders, cryptographic file hashes (such as MD5) fail to detect near-identical slices shared across splits. Training a high-capacity neural network on un-audited splits risks memorizing near-duplicate test slices and overestimating generalization performance.

This paper presents a reproducible, end-to-end experimental study of custom CNN classification on this 7,200-image MRI benchmark under strict cross-split near-duplicate auditing. Rather than relying on large pre-trained ImageNet backbones, we design and train a compact 1.23M-parameter custom CNN from scratch so that every learned representation originates solely from leakage-controlled MRI data. Specifically, our contributions are:

1. **Empirical Cross-Split Duplicate Audit:** We combine MD5 hashing, 64-bit perceptual hashing ($\text{pHash}$), and $64 \times 64$ normalized cross-correlation ($\text{NCC}$) verification across all 7,200 images, documenting exact per-class cross-split leakage while preserving the official 1,600-image test set for transparent comparison.
2. **Leakage-Aware Pipeline and Custom CNN:** We implement a group-stratified training/validation split (`StratifiedGroupKFold`), anatomy-preserving MRI data augmentation, inverse-frequency class weighting, and a four-block VGG-inspired custom CNN [12] incorporating Batch Normalization [6], Spatial Dropout [10], and Global Average Pooling [11].
3. **Multi-Metric Evaluation and Post-Hoc Interpretability:** Beyond overall accuracy, we analyze per-class precision/recall/F1, One-vs-Rest (OvR) ROC-AUC, subgroup accuracy stratified by prior duplicate status, cross-repository domain shift, and logit-based Grad-CAM [5] saliency maps.

> *Disclaimer:* This system is an academic machine-learning research prototype evaluated on a single retrospective public dataset; it is not clinically validated and must not be used for medical diagnosis.

---

## II. Dataset Inspection and Leakage Control

### A. Dataset Composition and File Integrity

The locally inspected dataset comprises 7,200 files arranged into official `Training` (5,600 images; 1,400 per class) and `Testing` (1,600 images; 400 per class) directories across four classes: `glioma` ($y=0$), `meningioma` ($y=1$), `notumor` ($y=2$), and `pituitary` ($y=3$). Every file was structurally verified and fully decoded using Pillow. Zero files were corrupted or unreadable. Although all 7,200 filenames carry the `.jpg` extension, stream decoding revealed 7,196 JPEG streams and 4 PNG-encoded streams. Native color modes span three-channel `RGB` (4,129), 8-bit grayscale `L` (3,067), `RGBA` (3), and palette `P` (1). Image dimensions span 447 distinct resolutions with widths in $[150, 1375]$ px (mean $453.3$ px) and heights in $[167, 1446]$ px (mean $456.9$ px); the three most common dimensions are $512 \times 512$ (5,014 images), $225 \times 225$ (338), and $630 \times 630$ (90).

### B. Two-Stage Duplicate and Near-Duplicate Audit

To identify both byte-identical copies and re-encoded/resized duplicates without falsely grouping distinct dark-background MRI slices, we applied a two-stage audit across all 7,200 images:

1. **Exact hashing:** Raw file bytes were hashed via MD5, identifying 153 exact-duplicate clusters (340 images; 187 redundant copies), of which 138 occurred strictly within `Training`, 15 strictly within `Testing`, and **0** across the train–test boundary.
2. **Perceptual candidate generation and NCC verification:** Each image was converted to grayscale and fingerprinted with a 64-bit Discrete Cosine Transform perceptual hash ($\text{pHash}$). All pairs with Hamming distance $d_H \le 8$ (14,853 candidate pairs) were verified by computing the zero-mean unit-variance normalized cross-correlation ($\text{NCC}$) between $64 \times 64$ bilinearly resized grayscale thumbnails:

$$\text{NCC}(u, v) = \frac{1}{N} \sum_{i=1}^{N} \left(\frac{u_i - \mu_u}{\sigma_u + \epsilon}\right)\left(\frac{v_i - \mu_v}{\sigma_v + \epsilon}\right)$$

where $N = 4{,}096$ and $\epsilon = 10^{-6}$. Visual calibration across correlation bands established $\text{NCC} \ge 0.93$ as a conservative threshold that rejects unrelated low-contrast slices while retaining resized or contrast-recompressed copies.

Connected-component clustering via Union–Find over MD5 matches and verified pairs (7,380 pairs, including 2,587 cross-split pairs) uncovered 1,084 near-duplicate clusters encompassing 3,906 images, of which **564 clusters span both `Training` and `Testing`**. Crucially, 1,619 official training images near-duplicate 801 official test images—meaning **50.06%** of the official test set has near-identical counterparts in the raw training folder, including 374 of 400 (**93.50%**) *No Tumor* test images.

**TABLE I: Per-Class Dataset Accounting, Cross-Split Near-Duplicate Exclusions, and Final Leakage-Controlled Subsets**

| Class | Official Train (Raw) | Cross-Split Overlaps Removed | Intra-Train Exact Dups Removed | Clean Train Subset | Clean Val Subset | Official Test (Preserved) | Test Slices w/ Raw Train Near-Dup |
|---|---|---|---|---|---|---|---|
| Glioma (`0`) | 1,400 | 152 | 0 | 1,070 | 178 | 400 | 86 (21.50%) |
| Meningioma (`1`) | 1,400 | 171 | 10 | 1,045 | 174 | 400 | 150 (37.50%) |
| No Tumor (`2`) | 1,400 | 864 | 78 | 392 | 66 | 400 | 374 (93.50%) |
| Pituitary (`3`) | 1,400 | 432 | 37 | 798 | 133 | 400 | 191 (47.75%) |
| **Total** | **5,600** | **1,619** | **125** | **3,305** | **551** | **1,600** | **801 (50.06%)** |

### C. Leakage-Controlled Splitting Policy

To ensure comparability with the benchmark's evaluation protocol while eliminating train–test contamination:
- All 1,600 official `Testing` images were preserved without modification for final evaluation.
- All 1,619 training images belonging to any near-duplicate cluster present in `Testing` were excluded from the training pool (simultaneously removing all 3 cross-split label-conflict clusters).
- Within the remaining training pool, 125 redundant exact MD5 duplicates were collapsed to a single copy.
- The cleaned pool of 3,856 images was partitioned using `StratifiedGroupKFold` ($\approx 15\%$ validation, seed 42) grouped by near-duplicate cluster ID, yielding **3,305 training** and **551 validation** images with zero group overlap across `train`, `val`, and `test` (Table I and Fig. 1).

![Fig. 1. Per-class image counts in the final leakage-controlled training (3,305), validation (551), and preserved official testing (1,600) subsets.](../results/plots/dataset_split_distribution.png)

---

## III. Methodology

### A. Unified Preprocessing and MRI Augmentation

A single deterministic preprocessing graph is shared across training, validation, test evaluation, single-image CLI inference, and Grad-CAM: raw image bytes are decoded into 3-channel RGB tensors (replicating single-channel grayscale intensities across channels), resized to $224 \times 224 \times 3$ via anti-aliased bilinear interpolation, cast to `float32`, and normalized to $[0, 1]$ via division by $255$.

To mitigate overfitting without distorting neuroanatomical structures, online stochastic augmentation is applied *exclusively* to the training split:
- Random horizontal flipping ($p=0.5$), justified by approximate bilateral cerebral hemisphere symmetry and the fact that tumor laterality does not alter class identity (vertical flips are excluded as anatomically implausible).
- Random rotation within $\pm 10^\circ$, random zoom within $\pm 10\%$, and width/height translation within $\pm 8\%$ using constant black ($0.0$) boundary fill matching MRI background.
- Random brightness ($\pm 10\%$) and contrast ($\pm 10\%$) perturbations to simulate inter-scanner intensity variation.

### B. Custom CNN Architecture

We construct a custom four-block CNN (`BrainTumorCNN`) from scratch in TensorFlow/Keras (Fig. 2 and Table II). Given an input tensor $X \in [0,1]^{224 \times 224 \times 3}$, Block 1 applies a single $3 \times 3$ convolution (32 filters) at full spatial resolution to bound computational cost, whereas Blocks 2, 3, and 4 each stack two $3 \times 3$ convolutions (64, 128, and 256 filters, respectively). Following Simonyan and Zisserman [12], two stacked $3 \times 3$ convolutions provide an effective $5 \times 5$ receptive field with fewer parameters and an additional ReLU non-linearity.

![Fig. 2. Block diagram of the custom four-block CNN (BrainTumorCNN; 1,233,380 total parameters, 1,231,012 trainable).](../results/plots/cnn_architecture.png)

**TABLE II: Architectural Specification and Parameter Distribution of `BrainTumorCNN`**

| Stage | Operations | Output Shape | Params |
|---|---|---|---|
| Input | RGB MRI slice $[0,1]$ | $224 \times 224 \times 3$ | 0 |
| Block 1 | $1\times[\text{Conv}_{3\times 3}(32),\text{BN},\text{ReLU}]$, $\text{MaxPool}_{2\times 2}$ | $112 \times 112 \times 32$ | 992 |
| Block 2 | $2\times[\text{Conv}_{3\times 3}(64),\text{BN},\text{ReLU}]$, $\text{MaxPool}_{2\times 2}$, $\text{SpatialDrop}(0.1)$ | $56 \times 56 \times 64$ | 55,808 |
| Block 3 | $2\times[\text{Conv}_{3\times 3}(128),\text{BN},\text{ReLU}]$, $\text{MaxPool}_{2\times 2}$, $\text{SpatialDrop}(0.1)$ | $28 \times 28 \times 128$ | 222,208 |
| Block 4 | $2\times[\text{Conv}_{3\times 3}(256),\text{BN},\text{ReLU}]$, $\text{MaxPool}_{2\times 2}$, $\text{SpatialDrop}(0.1)$ | $14 \times 14 \times 256$ | 886,784 |
| GAP | `GlobalAveragePooling2D` | $256$ | 0 |
| FC Head | `Dense(256)`, BN, ReLU, `Dropout(0.5)` | $256$ | 66,560 |
| Output | `Dense(4)`, Softmax | $4$ | 1,028 |
| **Total** | **Trainable: 1,231,012; Non-trainable BN: 2,368** | — | **1,233,380** |

Every convolutional layer omits bias terms (`use_bias=False`), uses He-normal initialization [7] and $L_2$ kernel weight decay ($\lambda = 10^{-4}$), and is followed immediately by Batch Normalization [6] and ReLU activation. Each block concludes with $2 \times 2$ Max Pooling, with `SpatialDropout2D` ($p = 0.10$) [10] applied after Blocks 2–4 to regularize correlated feature-map channels. Rather than flattening the $14 \times 14 \times 256$ tensor (50,176 features), `GlobalAveragePooling2D` [11] condenses spatial maps into a 256-dimensional descriptor, followed by `Dense(256)` + Batch Normalization + ReLU + `Dropout(0.50)` [9] and a four-unit Softmax output layer.

### C. Training Objective and Optimization Protocol

Because cross-split deduplication reduces *No Tumor* training samples to 392 versus 1,070 for *Glioma* (imbalance ratio $2.73 > 1.20$), we optimize class-weighted sparse categorical cross-entropy plus $L_2$ weight decay:

$$\mathcal{L}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} w_{y_i} \log p_{\theta}(y_i \mid X_i) + \lambda \sum_{\ell} \|W^{(\ell)}\|_F^2$$

where balanced inverse-frequency weights $w_c = N_{\text{train}} / (4 N_c)$ equal $w_0 = 0.7722$ (*Glioma*), $w_1 = 0.7907$ (*Meningioma*), $w_2 = 2.1078$ (*No Tumor*), and $w_3 = 1.0354$ (*Pituitary*).

Training uses the Adam optimizer [8] ($\eta_0 = 10^{-3}$, batch size $B = 32$, maximum 40 epochs, global seed 42) on an Apple M2 processor running Python 3.11.15 and TensorFlow 2.20.0. Three callbacks monitor unweighted validation loss: `ModelCheckpoint` (saving the lowest-`val_loss` weights), `ReduceLROnPlateau` ($\text{factor}=0.3$, $\text{patience}=3$, $\eta_{\min}=10^{-6}$), and `EarlyStopping` ($\text{patience}=8$, restoring best weights).

### D. Logit-Based Grad-CAM Explainability

For visual interpretability, we compute Grad-CAM [5] on the last convolutional activation map before final pooling (`block4_2_relu`, $A \in \mathbb{R}^{28 \times 28 \times 256}$). To prevent gradient vanishing when Softmax confidence approaches $1.0$, channel importance weights $\alpha_k^c$ are computed from the pre-softmax logit $z^c$:

$$\alpha_k^c = \frac{1}{28 \times 28} \sum_{u=1}^{28}\sum_{v=1}^{28} \frac{\partial z^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{256} \alpha_k^c A^k\right)$$

normalized to $[0,1]$, bicubically upsampled to $224 \times 224$, and alpha-blended ($\alpha = 0.4$) onto the input slice.

---

## IV. Experimental Results and Discussion

### A. Training Convergence

Training ran for 21 epochs (91.35 minutes) before `EarlyStopping` triggered (Fig. 3). During initial epochs at $\eta = 10^{-3}$, Batch Normalization running statistics exhibited validation-loss oscillations typical of small-batch training under stochastic augmentation. When `ReduceLROnPlateau` lowered the learning rate to $3 \times 10^{-4}$ after Epoch 12, validation performance stabilized sharply at **Epoch 13**, reaching a minimum validation loss of **0.7961** and a peak validation accuracy of **75.14%** (training accuracy 79.73%). Subsequent decays to $9 \times 10^{-5}$ (Epoch 16) and $2.7 \times 10^{-5}$ (Epoch 19) increased training accuracy to 84.51% without further lowering validation loss; weights from Epoch 13 were therefore restored and verified upon reload.

![Fig. 3a. Training and validation accuracy across 21 epochs (best checkpoint at Epoch 13).](../results/plots/training_accuracy.png)

![Fig. 3b. Training and validation loss across 21 epochs.](../results/plots/training_loss.png)

### B. Test-Set Classification Performance

Evaluated once on the held-out official test set (1,600 images; 28.21 s inference time), `BrainTumorCNN` achieves an overall test accuracy of **70.06%** (1,121/1,600 correct), balanced accuracy of **70.06%**, macro precision of **0.7422**, macro F1-score of **0.6653**, Cohen's $\kappa$ of **0.6008**, Matthews correlation coefficient (MCC) of **0.6298**, multi-class log loss of **1.0901**, and a macro OvR ROC-AUC of **0.9157** (micro-average AUC **0.8949**; Table III and Fig. 4).

**TABLE III: Per-Class and Aggregate Performance on the Official Test Set ($N = 1{,}600$)**

| Class / Summary | Precision | Recall | F1-Score | OvR ROC-AUC | Support |
|---|---|---|---|---|---|
| Glioma | 0.8667 | 0.6500 | 0.7429 | 0.8779 | 400 |
| Meningioma | 0.7851 | 0.2375 | 0.3647 | 0.8493 | 400 |
| No Tumor | 0.7230 | 0.9200 | 0.8097 | 0.9517 | 400 |
| Pituitary | 0.5940 | 0.9950 | 0.7439 | 0.9839 | 400 |
| **Macro Avg** | **0.7422** | **0.7006** | **0.6653** | **0.9157** | **1,600** |
| **Weighted Avg** | **0.7422** | **0.7006** | **0.6653** | — | **1,600** |

![Fig. 4. One-vs-Rest ROC curves on the 1,600-image official test set (macro AUC = 0.9157, micro-average AUC = 0.8949).](../results/plots/roc_curves.png)

### C. Confusion Analysis, Class-Weight Shift, and Leakage Subgroups

The confusion matrix (Fig. 5) reveals a pronounced asymmetry between ranking quality and argmax recall. Although *Meningioma* achieves a solid OvR ROC-AUC of 0.8493 and high precision (0.7851), its argmax recall is 0.2375 (95/400), with 193 slices predicted as *Pituitary* and 86 as *No Tumor*. Conversely, *Pituitary* reaches 0.9950 recall (398/400) and *No Tumor* reaches 0.9200 recall (368/400). Two mechanisms explain this behavior:

1. **Prior mismatch induced by inverse-frequency weighting:** Removing 864 cross-split *No Tumor* duplicates elevated $w_2$ to 2.1078 ($2.67\times w_1$), whereas the official test set retains a uniform 400-per-class prior. Consequently, mean predicted test probabilities shifted toward *Pituitary* (0.3930) and *No Tumor* (0.3137) at the expense of *Meningioma* (0.0894).
2. **Multi-repository domain shift:** Inspection of high-confidence misclassifications confirms that *Glioma*/*Meningioma* $\rightarrow$ *No Tumor* errors occur predominantly on bright-skull axial slices from the SARTAJ subset whose global intensity distribution resembles Br35H *No Tumor* scans, whereas *Meningioma* $\rightarrow$ *Pituitary* confusions occur on dark-background T1 coronal/sagittal slices shared across Figshare tumor classes.

![Fig. 5. Confusion matrix on the 1,600-image official test set.](../results/confusion_matrix.png)

Crucially, stratifying the 1,600 test images by whether they *originally* possessed a near-duplicate in the raw `Training` folder (even though all 1,619 matching training copies were excluded prior to training) reveals a 14.20 percentage-point gap (Table IV): test slices from canonical scan groups that had raw-train near-duplicates achieve **77.15%** accuracy (618/801), whereas test slices without raw-train near-duplicates achieve **62.95%** (503/799). This empirically demonstrates both why un-deduplicated splits on composite MRI benchmarks yield inflated $>95\%$ scores and why cross-split duplicate auditing is essential for credible reporting.

**TABLE IV: Test Accuracy Stratified by Presence of Raw Training Near-Duplicates (All Matching Training Copies Removed Before Training)**

| Official Test Set Subgroup | Test Slices | Accuracy |
|---|---|---|
| Had near-duplicate in raw `Training` *(removed prior to training)* | 801 | 0.7715 (77.15%) |
| No near-duplicate in raw `Training` | 799 | 0.6295 (62.95%) |
| **All Official Test Slices** | **1,600** | **0.7006 (70.06%)** |

### D. Grad-CAM Visual Interpretability

Fig. 6 displays logit-based Grad-CAM overlays from `block4_2_relu` across correctly classified and misclassified test slices. On correctly classified *Glioma* and *Pituitary* slices, peak activations localize over hyperintense parenchymal lesions and the sellar/sphenoid region, respectively. On several dark-background slices (particularly *Meningioma*), zero-padding across seven stacked $3 \times 3$ convolutions (`padding="same"`) produces peripheral frame activations prior to Global Average Pooling, illustrating that Grad-CAM heatmaps serve strictly as model-debugging aids rather than clinical tumor segmentations.

![Fig. 6. Grad-CAM saliency gallery on official test images (top row: preprocessed 224x224 input; bottom row: block4_2_relu Grad-CAM overlay; green titles denote correct predictions, red titles denote misclassifications).](../results/gradcam/gradcam_gallery.png)

---

## V. Limitations and Future Work

First, the public benchmark lacks patient identifiers; although $\text{pHash} + \text{NCC}$ clustering removes identical and adjacent near-duplicate slices across splits, anatomically distant slices from the same 3D volume could remain separated. Second, source-repository differences in contrast protocol and skull brightness create shortcut cues across sub-collections. Third, 2D single-slice classification omits volumetric 3D context and multi-sequence MRI protocols (T1, T1c, T2, FLAIR). Future work will incorporate skull-stripping and intensity standardization, post-hoc probability calibration (temperature scaling and prior adjustment to correct class-weight threshold shift), and comparative evaluation against pre-trained volumetric and Vision Transformer architectures on patient-stratified multi-institutional cohorts.

---

## VI. Conclusion

We presented a complete, reproducible custom CNN pipeline for four-class brain MRI tumor classification paired with rigorous two-stage duplicate auditing. Auditing all 7,200 benchmark images revealed that half of the official test set (801/1,600) had resized or re-encoded near-duplicates in the raw training folder despite zero exact MD5 cross-split matches. Trained strictly from scratch on the deduplicated split (3,305 train, 551 validation), our 1.23M-parameter CNN achieved 70.06% accuracy and 0.9157 macro OvR ROC-AUC on the untouched 1,600-image official test set, providing an honest, leakage-controlled baseline alongside transparent subgroup and Grad-CAM analyses.

---

## References

[1] M. Nickparvar, "Brain Tumor MRI Dataset," Kaggle, 2021, doi: 10.34740/KAGGLE/DSV/2645886.  
[2] J. Cheng *et al.*, "Enhanced performance of brain tumor classification via tumor region augmentation and partition," *PLOS ONE*, vol. 10, no. 10, p. e0140381, 2015, doi: 10.1371/journal.pone.0140381.  
[3] S. Bhuvaji, A. Kadam, P. Bhumkar, S. Dedge, and S. Kanchan, "Brain Tumor Classification (MRI)," Kaggle, 2020, doi: 10.34740/KAGGLE/DSV/1183165.  
[4] A. Hamada, "Br35H :: Brain Tumor Detection 2020," Kaggle, 2020.  
[5] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74.  
[6] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. Int. Conf. Mach. Learn. (ICML)*, vol. 37, 2015, pp. 448–456.  
[7] K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2015, pp. 1026–1034, doi: 10.1109/ICCV.2015.123.  
[8] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015.  
[9] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *J. Mach. Learn. Res.*, vol. 15, no. 56, pp. 1929–1958, 2014.  
[10] J. Tompson, R. Goroshin, A. Jain, Y. LeCun, and C. Bregler, "Efficient object localization using convolutional networks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2015, pp. 648–656, doi: 10.1109/CVPR.2015.7298664.  
[11] M. Lin, Q. Chen, and S. Yan, "Network in network," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2014.  
[12] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015.
