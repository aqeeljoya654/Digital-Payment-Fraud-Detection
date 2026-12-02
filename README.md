# Digital Payment Fraud Detection

Detecting fraudulent card transactions on highly imbalanced data, and comparing how different approaches handle the imbalance.

## Question

Which transaction patterns indicate fraud, and how well can a model detect them?

## Data

- Source: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group, Kaggle)
- Size: 284,807 transactions, 31 columns (`Time`, `V1`-`V28`, `Amount`, `Class`)
- Fraud share: 492 frauds, about 0.173% of all transactions
- Note: `V1`-`V28` are anonymized PCA components, so they cannot be interpreted individually. The dataset is not included in this repository. Download `creditcard.csv` from Kaggle and place it next to the notebook.

## Method

1. **Exploration:** class balance, transaction amounts by class, time-of-day pattern.
2. **Preprocessing:** `Hour` created from `Time`; `Amount` and `Hour` scaled with `RobustScaler` (fitted on training data only); stratified 80/20 train/test split.
3. **Handling imbalance:** no handling (baseline), class weights, and SMOTE. SMOTE is applied inside an `imblearn` pipeline, so it only touches the training data.
4. **Models:** Logistic Regression (three variants), Random Forest, XGBoost.
5. **Evaluation:** precision, recall, F1 and PR-AUC on the untouched test set (56,962 transactions, 98 frauds). Accuracy is not used as the main metric because a model that predicts "no fraud" every time would already score about 99.8%.

## Results

| Model | Precision | Recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- |
| XGBoost | 0.882 | 0.837 | 0.859 | 0.883 |
| Random Forest | 0.938 | 0.776 | 0.849 | 0.875 |
| Logistic Regression (baseline) | 0.818 | 0.643 | 0.720 | 0.738 |
| Logistic Regression (SMOTE) | 0.056 | 0.918 | 0.105 | 0.728 |
| Logistic Regression (class weights) | 0.056 | 0.908 | 0.106 | 0.721 |

XGBoost performed best, with the highest PR-AUC (0.883) and F1 (0.859). It caught 82 of the 98 frauds with 11 false alarms. Random Forest had the highest precision (0.938, 5 false alarms) but missed more fraud (22 of 98). SMOTE and class weights raised the recall of Logistic Regression from 0.643 to about 0.91, but precision fell from 0.818 to 0.056 (about 1,500 false alarms) and PR-AUC did not improve.

## Conclusions

1. **Best model:** XGBoost, with PR-AUC 0.883 against 0.738 for the Logistic Regression baseline.
2. **Imbalance handling:** For Logistic Regression, class weights and SMOTE caught more fraud (recall 0.64 to about 0.91) but flagged about 1,500 genuine transactions, so they did not make the model better overall. The tree-based models handled the imbalance well with class weighting alone.
3. **Why not accuracy:** Fraud is only 0.17% of the data, so a model that never flags fraud would reach about 99.8% accuracy and catch nothing.
4. **Threshold:** The 0.5 threshold is a default. In practice a bank would choose it from the cost of a missed fraud versus a blocked genuine payment.

## Limitations

- The features are anonymized, so the model cannot be explained feature by feature.
- The data covers only two days from one set of European cardholders, so results may not carry over to other banks or periods.
- A single stratified train/test split is used, not time-based validation, and the threshold was not tuned on separate validation data.

## How to run

```
pip install -r requirements.txt
jupyter notebook fraud_detection.ipynb
```

Place `creditcard.csv` in the same folder as the notebook.

## Tools

Python, Pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, Matplotlib, Seaborn, Jupyter Notebook
