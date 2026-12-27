# Logistic Regression from Scratch

A binary classifier built with **NumPy only** that predicts whether a breast tumor is malignant or benign.

Week 8 project of the **MCC – Foundational Mathematics for AI** course.

## Overview

The model, optimizer, feature scaling and evaluation metrics are all implemented by hand. scikit-learn is used **only to load the dataset**.

**Pipeline:** data → split → standardization → sigmoid → forward pass → loss → gradients → gradient descent → prediction → evaluation

## Features

- Overflow-safe sigmoid and clipped Binary Cross-Entropy loss
- Analytical gradients verified with a numerical gradient check
- Full-batch gradient descent with a recorded loss history
- Learning rate comparison
- Accuracy, precision, recall, F1 and confusion matrix from scratch
- Robustness check over 30 different train/test splits

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), loaded with `sklearn.datasets.load_breast_cancer`.

| Property | Value |
|---|---|
| Samples | 569 |
| Features | 30 numeric |
| Malignant (positive class, 1) | 212 |
| Benign (0) | 357 |
| Train / test split | 455 / 114 (80% / 20%) |

The original labels are flipped so that **malignant = 1**, the class we want to detect. Standardization uses the mean and standard deviation of the training set only, to avoid data leakage.

## The Math

| Step | Formula |
|---|---|
| Linear score | $z = Xw + b$ |
| Sigmoid | $\hat{y} = \dfrac{1}{1 + e^{-z}}$ |
| Loss | $L = -\dfrac{1}{m}\sum \left[ y\log\hat{y} + (1-y)\log(1-\hat{y}) \right]$ |
| Gradients | $\dfrac{\partial L}{\partial w} = \dfrac{1}{m}X^T(\hat{y}-y)$, $\quad \dfrac{\partial L}{\partial b} = \dfrac{1}{m}\sum(\hat{y}-y)$ |
| Update | $w \leftarrow w - \alpha \dfrac{\partial L}{\partial w}$, $\quad b \leftarrow b - \alpha \dfrac{\partial L}{\partial b}$ |

## Results

### Choosing the learning rate

500 epochs each, compared on training loss only:

| Learning rate | Final training loss |
|---|---|
| 0.001 | 0.3284 |
| 0.01 | 0.1328 |
| **0.1 (chosen)** | **0.0746** |
| 0.5 | 0.0578 |

`0.5` reaches a lower loss, but `0.1` was chosen as a more conservative step that already performs well.

![Effect of the learning rate](images/learning_rates.png)

### Training loss

The loss decreases at every epoch, from 0.5204 after the first one to 0.0746 at epoch 500.

![Training loss curve](images/loss_curve.png)

### Metrics

| Metric | Train | Test |
|---|---|---|
| Accuracy | 0.9824 | 1.0000 |
| Precision | 0.9821 | 1.0000 |
| Recall | 0.9706 | 1.0000 |
| F1 | 0.9763 | 1.0000 |

<img src="images/confusion_matrix.png" alt="Confusion matrix on the test set" width="450">

### A more realistic estimate

The 100% test score comes from one small, easy split and should not be read as a perfect model. Over **30 different splits**:

| Metric | Mean | Min | Max |
|---|---|---|---|
| Accuracy | 0.976 | 0.939 | 1.000 |
| Recall | 0.954 | 0.886 | 1.000 |

Recall matters most here, because a false negative means a malignant tumor is reported as benign.

## Getting Started

```bash
git clone https://github.com/<username>/<repository>.git
cd <repository>
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook Yassin_Hassan_farag_Darwish.ipynb
```

Then run all cells. A fixed random seed (`42`) makes the results reproducible.

## Project Structure

```
.
├── Yassin_Hassan_farag_Darwish.ipynb
├── README.md
└── images/
    ├── learning_rates.png
    ├── loss_curve.png
    └── confusion_matrix.png
```

## Limitations and Future Work

- One small dataset: the test metrics change with the split.
- Possible improvements: stratified cross-validation, L2 regularization, and threshold tuning on a validation set.

> **Disclaimer:** This is an educational project, not a diagnostic tool.

## Author

**Yassin Hassan Farag Darwish**
