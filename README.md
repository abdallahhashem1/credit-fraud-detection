# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions in
a highly imbalanced dataset (fraud makes up a tiny fraction of all
transactions). Most features (`V1`...`V28`) are anonymized PCA components
with no interpretable meaning — the only two features that could be
reasoned about directly were `Time` and `Amount`.

## EDA — Key Findings

- **Severe class imbalance**: fraud represents roughly **0.158%** of
  transactions. This makes accuracy a meaningless metric here — a model
  predicting "not fraud" for everything would already score 99%+.
  F1-score and PR-AUC were used instead throughout the project.
- **`Amount` is heavily right-skewed**; a `log1p` transform made the
  distribution far more usable. Fraud and non-fraud amounts occupied
  different ranges — including some very *small* amounts, which turned out
  to carry real fraud signal rather than being noise (a known fraud
  pattern: testing a stolen card with a tiny charge before a larger one).
- **`Time` (raw seconds since dataset start) had no real-world meaning on
  its own**, so it was converted into `Hour_of_day`, which showed a
  different distribution shape between fraud and non-fraud transactions.
- **A handful of anonymized `V` features correlated strongly with
  `Class`** and showed visibly separated distributions between
  fraud/non-fraud — these were the features most likely to drive model
  performance.

## Data Processing Pipeline
1. Drop rows with missing `Amount`; log-transform `Amount`.
2. Engineer `Hour_of_day` from `Time`; drop the raw `Time` column.
3. Scale `Amount` and `Hour_of_day` with `StandardScaler`, **fit on
   training data only**, then applied (transform-only) to
   validation/test data using that same fitted scaler.
4. Apply **SMOTE oversampling to the training set only, after scaling** —
   never to validation/test data, since those must reflect the real
   (imbalanced) class distribution the model will face in production.
5. Evaluation always used probability-based threshold tuning (maximizing
   F1 via the precision-recall curve), rather than the default 0.5 cutoff.

## Model Comparison

| Model | F1 (test) | Precision | Recall | PR-AUC | Threshold |
|---|---|---|---|---|---|
| Logistic Regression | 0.7642 | 0.7043 | 0.8351 | 0.7222 | 1.000 |
| Random Forest | 0.8122 | 0.8000 | 0.8247 | 0.6964 | 0.823 |
| Voting (LR + RF, soft) | 0.8083 | 0.8125 | 0.8041 | 0.6771 | 0.911 |
| Neural Network (MLP) | 0.8290 | 0.8333 | 0.8247 | 0.8032 | 0.999 |
| **XGBoost** | **0.8705** | 0.8750 | 0.8660 | **0.8623** | 0.848 |

**XGBoost was the best-performing model overall**, by a meaningful margin
on both F1 and PR-AUC, and produced a well-calibrated threshold (0.848) —
unlike Logistic Regression and the Neural Network, both of which pushed
toward a near-1.0 threshold (see notes below).

### Why did Voting underperform Random Forest alone?
Voting averages predictions from both models, but Logistic Regression was
noticeably weaker on its own (particularly on PR-AUC). Averaging a strong
model (RF) with a weaker one (LR) pulled the combined prediction toward the
weaker model rather than improving on the stronger one. Voting tends to
help when the underlying models have comparable, complementary
performance — not when there's a clear gap between them, as was the case
here.

### Why XGBoost outperformed Random Forest
Gradient boosting (XGBoost) builds trees sequentially, with each new tree
specifically targeting the errors of the ones before it. Random Forest, by
contrast, builds independent trees in parallel (bagging). On structured/
tabular data like this, the sequential error-correction of boosting tends
to squeeze out more performance than bagging — which is exactly what
happened here.

### A note on threshold behavior
Logistic Regression and the Neural Network both settled on a best-threshold
near 1.0, rather than a moderate value. This is a sign of poorly calibrated
probabilities: after training on SMOTE-resampled data, models that compute
probabilities via a sigmoid activation tend to push predictions toward
extreme values (near 0 or 1). Random Forest and XGBoost, which derive
probabilities differently (fraction of trees / boosted log-odds), produced
better-calibrated, more moderate thresholds.

## Lessons Learned
- **Accuracy is actively misleading on imbalanced data** — a model can
  score 99%+ accuracy while catching zero fraud cases. F1 and PR-AUC gave
  a much more honest picture.
- **SMOTE must be applied to training data only, after scaling, and never
  to validation/test data** — otherwise metrics get evaluated against
  partially synthetic data that doesn't reflect the real-world class
  distribution.
- **The fitted scaler must be saved alongside the model** (not just the
  model itself), so that new/unseen data can be transformed identically to
  how the training data was. Here it's saved as part of the same pickle
  dictionary (`model`, `threshold`, `scaler`).
- **The default 0.5 classification threshold is arbitrary** — tuning it
  against F1 via the precision-recall curve made a real difference, and
  the "best" threshold itself (extreme vs. moderate) turned out to be a
  useful diagnostic for how well-calibrated a model's probabilities were.
- **Ensemble methods aren't automatically better** — Voting underperformed
  its strongest individual component here, a reminder that ensembling
  helps most when combining models of comparable quality.
- **Gradient boosting (XGBoost) outperformed bagging (Random Forest)** on
  this tabular, imbalanced problem, consistent with its widespread
  adoption in the ML community for structured data.

## Repository Structure
```
Project_Fraud/
├── data/split/                       # train.csv, val.csv, test.csv , trainval.csv (data.zip)
├── model/                            # saved model pickles
├── notebooks/
│   └── EDA.ipynb
├── src/
│   ├── credit_fraud_utils_data.py    # loading, cleaning, feature engineering, scaling, resampling
│   ├── credit_fraud_utils_eval.py    # metrics, PR-AUC, threshold search
│   ├── credit_fraud_train.py         # trains lr / rf / voting / nn / xgboost
│   └── predict.py                    # loads a saved model dict and evaluates it on any CSV
└── README.md
```

## How to Run
```powershell
# Train (from src/)
python credit_fraud_train.py --train_path ../data/split/train.csv --val_path ../data/split/val.csv --model rf --output ../model/model_rf.pkl

# Evaluate on any CSV (val or test)
python predict.py --data_path ../data/split/val.csv --model_path ../model/model_rf.pkl
```
