# Breast Cancer Tumor Classification with Scikit-Learn

This project uses the Breast Cancer Wisconsin (Diagnostic) dataset to predict whether a tumor is **benign (0)** or **malignant (1)** based on various measurements of cell nuclei from a breast mass. Built an end-to-end ML classification project using Python, Pandas, scikit-learn, and Matplotlib to predict breast tumors as benign or malignant.


---

## 1. Problem Overview

Early and accurate detection of malignant tumors is critical in breast cancer diagnosis. Using a labeled medical dataset, this project explores:

- How well standard machine learning models (Logistic Regression, Random Forest) can distinguish **benign** vs **malignant** tumors.
- Which features (e.g., radius, area, concavity) are most important for the prediction.
- How changing the **classification threshold** affects false positives and false negatives, which is crucial in a medical context.

---

## 2. Dataset

- **Source:** Breast Cancer Wisconsin (Diagnostic) dataset (from Kaggle / UCI).
- **Rows (samples):** 569
- **Target:** `diagnosis`
  - `0` = benign
  - `1` = malignant
- **Features:** 30 numeric features describing tumor properties such as:
  - `radius_mean`, `perimeter_mean`, `area_mean`
  - `concavity_mean`, `concave points_mean`
  - `radius_worst`, `area_worst`, `concave points_worst`, etc.

Preprocessing steps:
- Dropped non-predictive columns: `id`, `Unnamed: 32`.
- Encoded `diagnosis` from `{"M", "B"}` to `{1, 0}`.

---

## 3. Tech Stack

- **Language:** Python
- **Libraries:**
  - `pandas` – data loading and preprocessing
  - `scikit-learn` – model building, evaluation, feature importance
  - `numpy` – numerical utilities
  - `matplotlib` / `seaborn` (optional) – basic visualization

---

## 4. Methodology

1. **Data Loading & Cleaning**
   - Load `data.csv` with `pandas`.
   - Remove `id` and empty `Unnamed: 32` column.
   - Map `diagnosis`: `M → 1` (malignant), `B → 0` (benign).

2. **Feature/Target Split**
   - `X` = all feature columns (30 numeric features).
   - `y` = `diagnosis` (0/1).

3. **Train/Test Split**
   - Use `train_test_split` with:
     - `test_size = 0.2` (80% train, 20% test)
     - `stratify = y` to preserve benign/malignant ratio in both sets.
     - `random_state = 42` for reproducibility.

4. **Models**
   - **Logistic Regression** (with feature standardization using `StandardScaler` in a pipeline).
   - **Random Forest Classifier** (100 trees, `random_state = 42`).

5. **Evaluation Metrics**
   - Accuracy
   - Confusion matrix
   - Precision, recall, and F1-score per class (from `classification_report`).

6. **Feature Importance (Random Forest)**
   - Use `feature_importances_` to identify which features most influence predictions.

7. **Probability Threshold Analysis**
   - Use `predict_proba` and custom thresholds (0.3, 0.5, 0.7) to see how:
     - False positives (benign → malignant)
     - False negatives (malignant → benign)
     - Change as the decision boundary moves.

---

## 5. Key Results

### Logistic Regression (with StandardScaler)
- **Test accuracy:** ~0.965
- **Confusion matrix (threshold = 0.5):**

  |              | Predicted Benign | Predicted Malignant |
  |--------------|------------------|---------------------|
  | Actual Benign (0)   | 71               | 1                   |
  | Actual Malignant (1)| 3                | 39                  |

- Very good overall performance, but still **misses 3 malignant cases** (false negatives).

### Random Forest Classifier

- **Test accuracy:** ~0.974
- **Confusion matrix (threshold = 0.5):**

  |              | Predicted Benign | Predicted Malignant |
  |--------------|------------------|---------------------|
  | Actual Benign (0)   | 72               | 0                   |
  | Actual Malignant (1)| 3                | 39                  |

- Slightly higher accuracy than logistic regression.
- **0 false positives** and **3 false negatives** on the test set.

### Top Features (Random Forest)

The most important features for predicting malignancy were:

- `area_worst`
- `concave points_worst`
- `radius_worst`
- `perimeter_worst`
- `concave points_mean`
- `perimeter_mean`
- `radius_mean`
- `concavity_mean`
- `area_mean`
- `concavity_worst`

These emphasize both **tumor size** (area, radius, perimeter) and **boundary irregularity** (concavity, concave points) as key indicators of malignancy.

---

## 6. Threshold Analysis (Random Forest)

Using predicted probabilities for the malignant class:

- **Threshold = 0.50 (default)**
  - Confusion matrix: `[[72, 0], [3, 39]]`
  - 0 false positives, 3 false negatives.
  - Malignant precision = 1.00, recall = 0.93.

- **Threshold = 0.30 (more aggressive)**
  - Confusion matrix: `[[69, 3], [3, 39]]`
  - More false positives (3 benign flagged as malignant), still 3 false negatives.
  - Accuracy drops to ~0.95 with no gain in malignant recall.

- **Threshold = 0.70 (more conservative)**
  - Confusion matrix: `[[72, 0], [7, 35]]`
  - 0 false positives, but 7 false negatives (more missed cancers).
  - Malignant recall falls to ~0.83.

**Conclusion:** On this test set, a threshold of **0.5** offers the best trade-off between accuracy and clinically relevant errors. Lowering the threshold to 0.3 increases false alarms without catching more cancers, while raising it to 0.7 misses even more malignant cases.

---

## 7. How to Run

```bash
# Clone this repo
git clone <your-repo-url>
cd breast_cancer_project

# (Optional) create a virtual environment

# Install dependencies
pip install -r requirements.txt
# or
pip install pandas scikit-learn numpy matplotlib seaborn
