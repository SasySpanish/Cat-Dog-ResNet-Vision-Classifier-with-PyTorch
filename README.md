# Cat-Dog ResNet Vision Classifier with PyTorch
This repository contains a PyTorch-based binary image classifier for distinguishing cats and dogs, trained on the "Cats and Dogs Classification Dataset" on Kaggle (~25,000 images) using transfer learning with ResNet18. Achieves ~97.96% test accuracy.

---

## Dataset

The model was trained on the **[Cats and Dogs Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)** by Bhavik Jikadara (Kaggle).

### Key details:
- **Total images**: 24,998 (perfectly balanced)
- **Classes**: Cat (12,499 images), Dog (12,499 images)
- **Folder structure** (after download and extraction):
PetImages/
├── Cat/     ← 12,499 .jpg images of cats
└── Dog/     ← 12,499 .jpg images of dogs
text- **Size**: ~849 MB
- **License**: Apache 2.0
- **Notes**: No predefined train/test split in folders → the code in this repo performs a random 80/10/10 split (train/val/test) using `torch.utils.data.random_split`.

To use the dataset:
1. Download it from [Kaggle](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset?resource=download)
2. Extract the zip file
3. Place the `PetImages` folder (containing `Cat/` and `Dog/`) inside your project root as `pet/` (or adjust the `DATA_DIR` path in the training script)

---

## Results

- **Train accuracy** (final): 97.49%
- **Best validation accuracy**: 97.60%
- **Test accuracy**: **97.96%** (on ~2,500 unseen images)
- **Test loss**: 0.0531
- Training time: ~4 hours on Intel i5-6200U CPU (8 GB RAM)

---

## Requirements

```txt
torch
torchvision
numpy
matplotlib
tqdm
```
---

## Author
Developed by **[Salvatore Spagnuolo](https://github.com/SasySpanish)**  

---
