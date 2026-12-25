# Detecting Pneumonia in Children's Chest X-Rays

**A DenseNet-121 classifier that reached 98.7% recall on 624 test X-rays.**

`Python` · `PyTorch` · `torchvision` · `scikit-learn` · `MedMNIST` · MLSN, UC Davis (Fall 2026)

## Results (test set)

| Recall | Precision | Specificity | Accuracy | AUC |
|---|---|---|---|---|
| 98.7% | 90.0% | 81.6% | 92.3% | 0.981 |

| | Predicted normal | Predicted pneumonia |
|---|---|---|
| **Actual normal** | 191 | 43 |
| **Actual pneumonia** | 5 | 385 |

The model missed 5 of 390 pneumonia cases and raised false alarms on 43 of 234 normal images. Always guessing "pneumonia" would score 62.5% accuracy on this test set.

## My role

Tech Lead of a six-person team. I led the project end to end and contributed code for data cleaning, model selection and hyperparameter tuning.

## Data

[PneumoniaMNIST](https://medmnist.com): 5,856 pediatric chest X-rays labelled normal or pneumonia.

| Train | Validation | Test |
|---|---|---|
| 4,708 | 524 | 624 |

About 74% of training images are pneumonia, so we looked at recall, specificity and AUC, not accuracy alone.

## Approach

1. **Explored the data:** class balance, brightness differences and duplicate images
2. **Set baselines:** a dummy classifier and ResNet-18
3. **Compared models** on validation data, averaged over 3 seeds
4. **Inspected predictions** with Grad-CAM and error analysis

| Model | Validation AUC | Validation accuracy |
|---|---|---|
| ResNet-18 | 0.997 | 97.7% |
| ResNet-50 | 0.998 | 98.6% |
| EfficientNet-B4 | 0.977 | 92.2% |
| **DenseNet-121** | **0.999** | 98.2% |

The final model is an ImageNet-pretrained DenseNet-121 on 64×64 images.

## What we learned

- Validation scores were much higher than test scores, so validation alone overstated performance.
- Grad-CAM showed some false alarms relying on image edges and the neck area instead of the lungs.

## Limitations

- One small, low-resolution dataset that may not represent real clinical X-rays
- Grad-CAM was checked on only a few examples
- This is a student project and is **not for clinical use**
