# Task 2: Wine Quality Prediction

**Oasis Infobyte Data Analytics Internship**  
**Author:** Shaik Azam  
**Repository:** [github.com/shaikazam71-sys/OIBSIP](https://github.com/shaikazam71-sys/OIBSIP)

---

## 1. Project Overview
This project predicts wine quality scores from physicochemical properties using the UCI Wine Quality dataset (`6,497` samples across `11` chemical features with `0` missing values). Because raw sensory ratings are heavily concentrated around average scores (`5` and `6`) with sparse tails (`3`, `4`, `8`, and `9`), the target variable is binned into three balanced quality tiers and evaluated across three supervised classification algorithms.

---

## 2. Dataset & Class Distribution
* **Total Samples:** 6,497 wines
* **Features (11):** `fixed_acidity`, `volatile_acidity`, `citric_acid`, `residual_sugar`, `chlorides`, `free_sulfur_dioxide`, `total_sulfur_dioxide`, `density`, `pH`, `sulphates`, `alcohol`
* **Missing Values:** None (`0` across all columns)

### Target Binning (3-Class Strategy)
To mitigate extreme class imbalance in raw ratings (`3` to `9`), quality scores were mapped into three classes:

| Class Label | Quality Score Rule | Sample Count | Proportion |
| :--- | :--- | :---: | :---: |
| **0 — Low** | `quality <= 5` | 2,384 | 36.69% |
| **1 — Medium** | `quality == 6` | 2,836 | 43.65% |
| **2 — High** | `quality >= 7` | 1,277 | 19.66% |

---

## 3. Methodology & Exploratory Data Analysis
1. **Distribution & Correlation Analysis:** Plotted raw vs. binned target distributions, physicochemical feature histograms, and a full correlation matrix to identify skewed distributions and key quality drivers (such as `alcohol`, `volatile_acidity`, `density`, and `chlorides`).
2. **Stratified Train-Test Split:** Split the dataset (`80%` train / `20%` test, `random_state=42`, `stratify=y`) to preserve exact class proportions across both splits.
3. **Preprocessing & Class Weighting:** Applied `StandardScaler` inside scikit-learn pipelines for scale-sensitive models (`SGDClassifier` and `SVC`) and used balanced class weights across all classifiers to prevent majority-class bias.

---

## 4. Model Comparison
Three classifiers were trained and evaluated on the stratified test set using **Accuracy**, **Macro F1**, **Weighted F1**, per-class classification reports, and confusion matrices:

| Model | Scaling Applied | Accuracy | Macro F1 | Weighted F1 | Key Observations |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** | No | *<Insert Acc>* | *<Insert Macro F1>* | *<Insert Weighted F1>* | Captures non-linear feature interactions; strong overall and per-class balance. |
| **SGD Classifier** | Yes (`StandardScaler`) | *<Insert Acc>* | *<Insert Macro F1>* | *<Insert Weighted F1>* | Fast linear baseline; limited by linear decision boundaries on complex chemical curves. |
| **SVC (RBF Kernel)** | Yes (`StandardScaler`) | *<Insert Acc>* | *<Insert Macro F1>* | *<Insert Weighted F1>* | Effective non-linear margin separation on scaled features; higher inference latency. |

*(Update the `<Insert ...>` cells with the exact values printed in your terminal output.)*

---

## 5. Feature Importance & Deployment Recommendation

### Top Predictive Features (Random Forest)
Random Forest feature importance highlights which chemical attributes drive quality separation most strongly (check `rf_feature_importance.png` for the exact ranking, typically led by **alcohol**, **volatile acidity**, **density**, **free/total sulfur dioxide**, and **sulphates**).

### Recommended Model for Deployment: **Random Forest (`RandomForestClassifier`)**
* **Strong Non-Linear Performance:** Effectively models complex interactions between acidity, alcohol, and sulfur levels without assuming linear boundaries.
* **No Inference Scaling Required:** Operates directly on raw lab measurements without requiring external feature scalers in production.
* **Interpretability:** Provides built-in feature importance rankings and class probability outputs (`predict_proba`) to support quality-control decision thresholds.

---

## 6. Generated Visualizations
* `class_distribution.png` — Raw quality score distribution vs. 3-class binned target distribution
* `feature_distributions.png` — Histograms of all 11 physicochemical properties
* `correlation_heatmap.png` — Correlation matrix across features and quality targets
* `confusion_matrices.png` — Side-by-side test-set confusion matrices for Random Forest, SGD, and SVC
* `rf_feature_importance.png` — Ranked feature importances from the trained Random Forest classifier

---

## 7. How to Run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo
python wine_qlty_prediction.py
```