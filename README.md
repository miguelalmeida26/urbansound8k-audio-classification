# UrbanSound8K Audio Classification

Audio classification project based on the **UrbanSound8K** dataset, exploring different feature representations, neural network architectures, and adversarial robustness.

This project compares classical audio features and deep learning models, and evaluates how model complexity impacts adversarial robustness.

---

## Project Overview

The pipeline includes:

1. **Data augmentation**
   - Time stretching
   - Pitch shifting
   - Additive noise

2. **Feature extraction**
   - MFCC (Mel Frequency Cepstral Coefficients)
   - Mel Spectrograms

3. **Model training**
   - Simple CNN
   - EfficientNet (ImageNet pretrained weights)

4. **Evaluation**
   - Accuracy and classification metrics
   - Adversarial robustness using DeepFool

---

## Experiments

Four model–feature combinations were evaluated:

| Model | Input Features |
|---|---|
| CNN | MFCC |
| CNN | Mel Spectrogram |
| EfficientNet | MFCC |
| EfficientNet | Mel Spectrogram |

All experiments follow the official **UrbanSound8K 10-fold split**.  
Training uses augmented samples, while validation and test sets use only original audio.

---

## Results (summary)

| Model | Features | Test Accuracy |
|---|---|---|
| CNN | MFCC | 64.08% |
| CNN | Mel Spectrogram | 70.59% |
| EfficientNet | MFCC | 70.47% |
| EfficientNet | Mel Spectrogram | **74.10% (best)** |

Key observation:

- Models with higher accuracy (especially EfficientNet + Mel Spectrogram) showed **lower adversarial robustness** under DeepFool.
- Simpler models achieved lower accuracy but were more robust to input perturbations.

This highlights the trade-off between accuracy and adversarial robustness in audio classification.

---

## Project Structure

```
project/
│
├── notebooks/              # Full pipeline notebooks
├── data/                   # Generated artifacts (ignored in git)
├── UrbanSound8K/           # Audio files (not tracked)
├── helpers.py              # Training and evaluation utilities
├── requirements.txt
└── README.md
```

---

## Notes

- The UrbanSound8K dataset is **not included** in this repository.
- Generated `.npy` files are ignored to keep the repository lightweight.
- DeepFool is applied in feature space (MFCC / Mel representations).
