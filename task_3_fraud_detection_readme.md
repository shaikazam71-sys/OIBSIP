# Task 3: Credit Card Fraud Detection

## Overview

This project analyzes credit card transactions and builds machine-learning models to identify fraudulent transactions. The work is part of the Oasis Infobyte Data Analytics Internship and uses Python, pandas, scikit-learn, and imbalanced-learn.

The Jupyter notebook for this task is [`Task3_Fraud_Detection.ipynb`](./Task3_Fraud_Detection.ipynb).

## Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), which contains 284,807 transactions and 31 columns:

- `Time`: seconds elapsed between the transaction and the first transaction in the dataset
- `V1` through `V28`: anonymized, PCA-transformed features
- `Amount`: transaction amount
- `Class`: target label (`0` = legitimate, `1` = fraudulent)

There are 284,315 legitimate transactions and 492 fraudulent transactions. The dataset is highly imbalanced, with fraudulent transactions representing only about 0.17% of all records.

## Analysis and Modeling

The notebook performs the following steps:

1. Loads and inspects the dataset.
2. Checks dataset shape and missing values.
3. Compares transaction amounts and identifies peak fraud hours.
4. Visualizes transaction amounts and fraud activity by hour.
5. Drops the target column and splits the data into 80% training and 20% testing data using stratified sampling.
6. Applies feature scaling using `StandardScaler`.
7. Uses SMOTE to balance the training data.
8. Trains Logistic Regression and Random Forest classifiers.
9. Evaluates both models using ROC-AUC, precision, recall, F1-score, and confusion matrices.
10. Reviews the strongest features identified by both models.

## Key Findings

- The dataset has 284,807 rows and no missing values.
- Legitimate transactions have a median amount of 22.00, while fraudulent transactions have a median amount of 9.25.
- The top hours with the most recorded fraudulent transactions are 2:00, 11:00, 18:00, 17:00, and 15:00.
- Random Forest is the stronger and more reliable classifier for this dataset.
- The most important Random Forest features include `V14`, `V10`, `V4`, `V12`, and `V17`.

## Model Results

The models were evaluated on the untouched test set of 56,962 transactions.

| Model | ROC-AUC | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9708 | 97.41% | 5.78% | 91.84% | 10.88% |
| Random Forest | 0.9685 | 99.95% | 87.10% | 82.65% | 84.82% |

### Random Forest Confusion Matrix

```text
[[56852    12]
 [   17    81]]
```

The Random Forest model correctly identified 81 of 98 fraudulent transactions in the test set and produced only 12 false positives for legitimate transactions.

## Recommendations

- Prefer Random Forest over Logistic Regression when false positives and false negatives are both costly.
- Tune the fraud-classification threshold to balance recall and precision for the organization's operational needs.
- Combine model predictions with transaction context, velocity checks, and additional verification rules before blocking transactions.
- Retrain and monitor the model regularly because fraud patterns change over time.
- Track precision, recall, F1-score, false-positive rate, and fraud-loss savings rather than relying on accuracy alone.

## How to Run

1. Create or activate a Python environment.
2. Install the required packages:

   ```bash
   pip install pandas matplotlib seaborn scikit-learn imbalanced-learn
   ```

3. Download `creditcard.csv` and place it in the project folder.
4. Open [`Task3_Fraud_Detection.ipynb`](./Task3_Fraud_Detection.ipynb) in Jupyter Notebook or VS Code.
5. Update the dataset path in the first data-loading cell if necessary:

   ```python
   df = pd.read_csv("creditcard.csv")
   ```

6. Run all notebook cells from top to bottom.
