# Binary Image Classification: T-shirts vs Full-sleeve Shirts

A classical machine-learning pipeline that classifies clothing images as **t-shirts** or **full-sleeve shirts**, comparing hand-crafted image features and several classifiers.

## Approach

1. **Data exploration:** visualising the training images and analysing zero-valued pixels
2. **Feature extraction** with scikit-image:
   - Histogram of Oriented Gradients (HOG)
   - Canny edge detection
   - Harris corner detection (sleeve edges are a strong cue)
3. **Dimensionality reduction** with PCA
4. **Models compared** with k-fold cross-validation:
   - Logistic Regression
   - Support Vector Machine (SVC)
   - k-Nearest Neighbours (k = 28)
   - Random Forest
5. Final model trained on the best feature set and saved with `joblib` / `pickle`

## Data and weights

The notebook expects `TrainData.csv`, `TrainLabels.csv` and `TestData.csv` (flattened pixel values) in the same folder. These files, along with the extracted features and trained weights, are too large for GitHub:

👉 **[Download data, features and weights (Google Drive)](https://drive.google.com/drive/folders/1_gdCJuJEJBssH2khdxrmRx8WSBEOXsOl?usp=sharing)**

## Running

```bash
pip install -r requirements.txt
jupyter notebook "Binary Classification.ipynb"
```

Feature extraction is slow. The notebook caches HOG features in `hog_features.pickle`, so you can skip that step after the first run.
