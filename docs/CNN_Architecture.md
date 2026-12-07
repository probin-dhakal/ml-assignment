# CNN Architecture

*Auto-generated from the Keras model by `python main.py --mode train`. Shapes exclude the batch dimension.*

## Overview

A custom convolutional neural network trained **from scratch** (no pre-trained weights).

* Input: 224 x 224 x 3 RGB image scaled to [0, 1]
* Four convolutional blocks with [32, 64, 128, 256] filters and [1, 2, 2, 2] 3x3 convolutions per block
  (each convolution followed by Batch Normalisation and ReLU, each block ended by 2x2 max pooling)
* Spatial dropout (0.1) after blocks 2-4
* Global Average Pooling -> Dense(256) -> BN -> ReLU -> Dropout(0.5) -> Dense(4) -> Softmax
* L2 weight decay 0.0001 on convolution and dense kernels
* Total parameters: **1,233,380** (trainable: 1,231,012; non-trainable BN statistics: 2,368)
* Grad-CAM target layer: `block4_2_relu`

![CNN architecture](../results/plots/cnn_architecture.png)

```mermaid
flowchart LR
    A["Input 224x224x3"] --> B1["Block 1: Conv 32, BN, ReLU, MaxPool -> 112x112x32"]
    B1 --> B2["Block 2: 2x Conv 64, BN, ReLU, MaxPool, SpatialDropout -> 56x56x64"]
    B2 --> B3["Block 3: 2x Conv 128, BN, ReLU, MaxPool, SpatialDropout -> 28x28x128"]
    B3 --> B4["Block 4: 2x Conv 256, BN, ReLU, MaxPool, SpatialDropout -> 14x14x256"]
    B4 --> G["Global Average Pooling -> 256"]
    G --> D["Dense 256, BN, ReLU, Dropout 0.5"]
    D --> O["Dense 4 + Softmax"]
```

## Design rationale

* **Stacked 3x3 convolutions (blocks 2-4).** Two 3x3 convolutions cover the receptive field of one 5x5
  convolution with fewer parameters and an additional non-linearity; this enlarges the final receptive
  field so that high-level features can cover an entire tumour region. Block 1 uses a single convolution
  because full-resolution convolutions dominate the computational cost.
* **Batch Normalisation** stabilises and accelerates training; convolutions therefore have no bias.
* **Global Average Pooling** replaces flattening, which reduces the head to 256 x 256
  weights, limits over-fitting, and preserves spatial feature maps for Grad-CAM.
* **Regularisation**: L2 weight decay, spatial dropout and 50 % dropout in the classifier head, together
  with training-only data augmentation.

## Per-block summary

| Block | Output shape | Parameters |
|---|---|---|
| mri_input | 224x224x3 | 0 |
| block1 | 112x112x32 | 992 |
| block2 | 56x56x64 | 55,808 |
| block3 | 28x28x128 | 222,208 |
| block4 | 14x14x256 | 886,784 |
| global_avg_pool | 256 | 0 |
| fc1 | 256 | 66,560 |
| predictions | 4 | 1,028 |

## Layer-by-layer table

| Layer | Type | Output shape | Trainable params | Non-trainable params |
|---|---|---|---|---|
| mri_input | InputLayer | 224x224x3 | 0 | 0 |
| block1_1_conv | Conv2D | 224x224x32 | 864 | 0 |
| block1_1_bn | BatchNormalization | 224x224x32 | 64 | 64 |
| block1_1_relu | ReLU | 224x224x32 | 0 | 0 |
| block1_pool | MaxPooling2D | 112x112x32 | 0 | 0 |
| block2_1_conv | Conv2D | 112x112x64 | 18,432 | 0 |
| block2_1_bn | BatchNormalization | 112x112x64 | 128 | 128 |
| block2_1_relu | ReLU | 112x112x64 | 0 | 0 |
| block2_2_conv | Conv2D | 112x112x64 | 36,864 | 0 |
| block2_2_bn | BatchNormalization | 112x112x64 | 128 | 128 |
| block2_2_relu | ReLU | 112x112x64 | 0 | 0 |
| block2_pool | MaxPooling2D | 56x56x64 | 0 | 0 |
| block2_spatial_dropout | SpatialDropout2D | 56x56x64 | 0 | 0 |
| block3_1_conv | Conv2D | 56x56x128 | 73,728 | 0 |
| block3_1_bn | BatchNormalization | 56x56x128 | 256 | 256 |
| block3_1_relu | ReLU | 56x56x128 | 0 | 0 |
| block3_2_conv | Conv2D | 56x56x128 | 147,456 | 0 |
| block3_2_bn | BatchNormalization | 56x56x128 | 256 | 256 |
| block3_2_relu | ReLU | 56x56x128 | 0 | 0 |
| block3_pool | MaxPooling2D | 28x28x128 | 0 | 0 |
| block3_spatial_dropout | SpatialDropout2D | 28x28x128 | 0 | 0 |
| block4_1_conv | Conv2D | 28x28x256 | 294,912 | 0 |
| block4_1_bn | BatchNormalization | 28x28x256 | 512 | 512 |
| block4_1_relu | ReLU | 28x28x256 | 0 | 0 |
| block4_2_conv | Conv2D | 28x28x256 | 589,824 | 0 |
| block4_2_bn | BatchNormalization | 28x28x256 | 512 | 512 |
| block4_2_relu | ReLU | 28x28x256 | 0 | 0 |
| block4_pool | MaxPooling2D | 14x14x256 | 0 | 0 |
| block4_spatial_dropout | SpatialDropout2D | 14x14x256 | 0 | 0 |
| global_avg_pool | GlobalAveragePooling2D | 256 | 0 | 0 |
| fc1 | Dense | 256 | 65,536 | 0 |
| fc1_bn | BatchNormalization | 256 | 512 | 512 |
| fc1_relu | ReLU | 256 | 0 | 0 |
| fc1_dropout | Dropout | 256 | 0 | 0 |
| predictions | Dense | 4 | 1,028 | 0 |

The same table is available as `results/model_layers.csv`.
