# Cross-dataset chest X-ray classification

Chest X-ray classifiers look great on the dataset they were trained on and noticeably worse on X-rays from somewhere else. This project measures how big that gap is, and how much of it two fixes close:

1. **Multi-source training:** train on two datasets instead of one
2. **Domain-adversarial training:** add a gradient reversal layer and a domain classifier, so the backbone is pushed to forget which dataset an image came from ([Ganin et al., 2016](https://arxiv.org/abs/1505.07818))

Each is tested on three backbones (ResNet50, Swin-T, DeiT), always on a dataset that was never used in training.

## Setup

| | Dataset | Images | Role |
|---|---|---|---|
| A | [COVID-19, Pneumonia and Normal Chest X-ray PA](https://doi.org/10.17632/jctsfj2sfn.1) (Asraf & Islam) | 4,575 | training (split 70/15/15) |
| B | [COVID / Pneumonia / Normal Chest X-ray Images](https://www.kaggle.com/datasets/sachinkumar413/covid-pneumonia-normal-chest-xray-images) | 5,228 | training (split 80/20) |
| C | [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) | 4,035 | **unseen test set** (1,345 per class, Lung Opacity excluded) |

Three classes: COVID-19, Normal, Pneumonia. ImageNet-pretrained backbones, partially frozen (only the last stage is fine-tuned), AdamW, cosine LR, early stopping on validation macro F1. Trained on a Kaggle T4 GPU.

**Metric:** macro F1 on Dataset C, and the *generalization drop* = in-dataset F1 on A's test set minus cross-dataset F1 on C (in F1 points, lower is better).

## Results

From the run in the notebook:

| Backbone | Training | In-dataset F1 | Unseen-dataset F1 | Drop |
|---|---|---:|---:|---:|
| ResNet50 | single-source | 0.952 | 0.833 | 12.0 |
| ResNet50 | multi-source | 0.949 | 0.891 | 5.9 |
| ResNet50 | adversarial | 0.954 | 0.893 | 6.1 |
| Swin-T | single-source | 0.960 | 0.839 | 12.1 |
| Swin-T | multi-source | 0.960 | 0.893 | 6.6 |
| Swin-T | adversarial | 0.951 | 0.895 | 5.6 |
| DeiT | single-source | 0.948 | 0.831 | 11.8 |
| DeiT | multi-source | 0.958 | 0.897 | 6.1 |
| DeiT | adversarial | 0.957 | 0.885 | 7.2 |

![Generalization drop](figures/generalization_drop.png)

## What I found

- **Every model loses about 12 F1 points on unseen data** when trained on one source, regardless of backbone.
- **Training on two sources is what actually helps.** It won back 5.4–6.6 F1 points on the unseen dataset for every backbone, and roughly halved the drop.
- **Gradient reversal works as a mechanism, but adds little on top.** The domain classifier's accuracy falls from ~80% to ~56% (close to chance) during training, and in t-SNE the dataset sub-clusters blur together. But the extra F1 over multi-source training was small and inconsistent: +0.2, +0.2 and −1.2 points here. An earlier full run gave +0.4, −0.8 and +1.9, so the effect is within run-to-run variation. The gain from pooling data was consistent across both runs (3.4–6.6 points).
- **"Normal" suffers most from the shift.** Single-source Normal F1 on unseen data was only 0.73–0.75 (vs 0.90+ for Pneumonia) and rose to 0.83–0.84 with two sources. Healthy X-rays apparently look more source-specific than diseased ones.

So for this setup, *where the training data comes from matters more than the architecture or the adversarial trick.*

![Domain classifier accuracy](figures/domain_acc_curve.png)

| Multi-source features | Adversarial features |
|---|---|
| ![t-SNE multi-source](figures/tsne_1.png) | ![t-SNE adversarial](figures/tsne_2.png) |

## Limitations

- All three datasets are public Kaggle/Mendeley collections, and COVID X-ray datasets are known to contain shortcuts (text markers, borders, classes from different hospitals). A model can score well partly by learning those. Real hospital data with scanner metadata would be a much stronger test.
- One run per configuration. The adversarial results moved by up to ~3 points between runs, so small differences shouldn't be over-read.
- Three-class classification. Clinical X-ray reading is multi-label.

## Running it

The notebook is written for Kaggle. Create a notebook with a GPU (T4), attach the three datasets above as inputs, upload `notebooks/cxr_domain_generalization.ipynb` and run all cells. Paths point to `/kaggle/input/...`. Change them if you run elsewhere. Packages are in `requirements.txt`.

```
notebooks/cxr_domain_generalization.ipynb   training, evaluation and all figures
figures/                                     plots exported from the notebook
```

## Credits

Gradient reversal from Ganin et al., *Domain-Adversarial Training of Neural Networks* (2016). Backbones from torchvision (ResNet50) and timm (Swin-T, DeiT).
