from credit_fraud_utils_eval import compute_metrics, compute_pr_auc
from credit_fraud_utils_data import clean_data, prepare_data, scale_data, split_features_target
import argparse
import pandas as pd
import pickle
import os

def parse_args():

    parser = argparse.ArgumentParser(description="Evaluate the saved fraud model on a CSV file")
    parser.add_argument("--data_path", type=str, required=True, help="Path to CSV file to evaluate")
    parser.add_argument("--model_path", type=str, default=os.path.join("model", "model_rf.pkl"),
                         help="Path to the saved model pickle")
    return parser.parse_args()


def main(csv_path: str, model_path: str):
    with open(model_path, "rb") as f:
        model_dict = pickle.load(f)

    model = model_dict["model"]
    threshold = model_dict["threshold"]
    scaler = model_dict["scaler"]

    data = pd.read_csv(csv_path)

    data = clean_data(data)
    data = prepare_data(data)
    data, _ = scale_data(data, fit=False, scaler=scaler)
    x_data, y_data = split_features_target(data)

    y_proba = model.predict_proba(x_data)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)


    f1, precision, recall = compute_metrics(y_data, y_pred)
    pr_auc = compute_pr_auc(y_data, y_proba)

    print(f"F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, PR-AUC: {pr_auc:.4f} , Threshold: {threshold:.4f}")


if __name__ == '__main__':
    args = parse_args()
    main(args.data_path, args.model_path)


'''
Val.csv
Model	 F1	      Precision	        Recall	      PR-AUC	  Threshold
rf      0.8421  	0.8889	        0.8000	      0.7694	    0.823 
lr      0.8114	    0.8353	        0.7889	      0.7652	    1.000 
NN      0.8876	    0.9494	        0.8333	      0.8157	    0.999 
voting  0.8263	    0.8961	        0.7667	      0.7400	    0.911
XGB     0.8721      0.9146          0.8333        0.8505        0.848
'''

'''
test.csv
rf      ---> F1: 0.8122, Precision: 0.8000, Recall: 0.8247, PR-AUC: 0.6964, Threshold: 0.8225
lr      ---> F1: 0.7642, Precision: 0.7043, Recall: 0.8351, PR-AUC: 0.7222, Threshold: 1.0000
nn      ---> F1: 0.8290, Precision: 0.8333, Recall: 0.8247, PR-AUC: 0.8032, Threshold: 0.9995
voting  ---> F1: 0.8083, Precision: 0.8125, Recall: 0.8041, PR-AUC: 0.6771, Threshold: 0.9113
xgboost ---> F1: 0.8705, Precision: 0.8750, Recall: 0.8660, PR-AUC: 0.8623 ,Threshold: 0.8483

'''