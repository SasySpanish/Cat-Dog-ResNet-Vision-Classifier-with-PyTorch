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

