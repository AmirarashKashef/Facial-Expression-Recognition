# Facial Expression Recognition

A lightweight custom CNN for recognizing facial expressions (7–8 emotion classes), benchmarked across three datasets: **FER2013**, **CK+**, and the combined **FER+CK+KDEF** corpus.

The architecture uses depthwise-separable convolutions with residual skip connections, batch normalization, max-norm kernel constraints, and dropout — a mini-Xception-style design that keeps the parameter count small while remaining competitive with much heavier backbones on FER2013.

## Results

| Dataset | Classes | Test images | Test accuracy |
|---|---|---|---|
| FER2013 | 7 | 7,165 | **64.2%** |
| FER + CK+ + KDEF (combined) | 8 | 6,571 | **70.1%** |
| CK+ (48×48) | 7 | 197 | 98%+ * |

\* CK+ is a small lab-collected dataset; near-perfect scores are typical and are reported here for completeness rather than as a robustness claim. FER2013, with in-the-wild images and a human-level benchmark of roughly 65±5%, is the more meaningful test.

### Training curves

| FER2013 | FER+CK+KDEF |
|---|---|
| ![FER2013](assets/fer2013_training_curves.png) | ![Combined](assets/fer_ckplus_kdef_training_curves.png) |

## Architecture

```
Input (96×96×3)
 ├─ SeparableConv 64 → BN → MaxPool
 ├─ SeparableConv 64 → BN → MaxPool → Dropout
 ├─ SeparableConv 128 ×2 → BN → MaxPool → Dropout
 ├─ Residual block (SeparableConv 128 ×2 + skip) → MaxPool → Dropout
 ├─ Residual block (SeparableConv 256 ×2 + skip) → MaxPool → Dropout
 ├─ SeparableConv 512 → BN → MaxPool
 └─ GAP → Dense 256 → BN → Dropout → Softmax
```

Training uses Adam with `ReduceLROnPlateau`, early stopping, and best-checkpoint saving; augmentation (rotation, shifts, zoom, horizontal flip) is applied to the training split only.

## Project structure

```
├── src/
│   ├── model.py     # Separable-conv residual CNN
│   ├── data.py      # Directory-based generators
│   ├── train.py     # Training CLI
│   └── evaluate.py  # Test metrics + confusion matrix
├── notebooks/       # Original experiment notebooks per dataset
├── assets/          # Result figures
└── models/          # Saved weights (not tracked)
```

## Setup

```bash
pip install -r requirements.txt
```

Datasets (not distributed here) should be arranged one folder per class:

```
data/fer2013/
├── train/{Angry,Disgust,Fear,Happy,Neutral,Sad,Surprise}/
└── test/{...}/
```

- FER2013: https://www.kaggle.com/datasets/msambare/fer2013
- CK+: https://www.kaggle.com/datasets/shawon10/ckplus
- FER+CK+KDEF combined: https://www.kaggle.com/datasets/sudarshanvaidya/random-images-for-face-emotion-recognition

## Usage

```bash
# Train on FER2013
python -m src.train data/fer2013/train data/fer2013/test --classes 7

# Evaluate + confusion matrix
python -m src.evaluate models/fer_best.h5 data/fer2013/test
```

## License

MIT — see [LICENSE](LICENSE).
