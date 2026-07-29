from sklearn.metrics import f1_score, precision_recall_curve, precision_score , recall_score
import numpy as np
from sklearn.metrics import auc

def compute_metrics(y_true, y_pred):
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    return f1, precision, recall


def compute_pr_auc(y_true, y_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    return pr_auc


def find_best_threshold(y_true, y_proba):

    precision, recall,  thresholds= precision_recall_curve(y_true, y_proba)
    precision, recall = precision[:-1], recall[:-1]

    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)

    return thresholds[best_idx], f1_scores[best_idx]

# for simple test
def evaluate_model(y_true, y_pred, y_proba):
    f1, precision, recall = compute_metrics(y_true, y_pred)
    pr_auc = compute_pr_auc(y_true, y_proba)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "pr_auc": pr_auc,
    }