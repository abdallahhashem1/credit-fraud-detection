import argparse
import pickle
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from credit_fraud_utils_eval import compute_metrics, compute_pr_auc, find_best_threshold
from credit_fraud_utils_data import (
    clean_data,
    load_data,
    prepare_data,
    resample_training_data,
    scale_data,
    split_features_target,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a fraud detection model")

    parser.add_argument("--train_path", type=str, required=True,
                         help="Path to train.csv")
    parser.add_argument("--val_path", type=str, required=True,
                         help="Path to val.csv")
    parser.add_argument("--model", type=str, default="lr",
                         choices=["lr", "rf", "voting", "nn" ,"XGBClassifier" ],
                         help="Which model to train: lr, rf,  voting , nn,or XGBClassifier ")
    parser.add_argument("--output", type=str, default="model_rf.pkl",
                         help="Where to save the trained model")

    return parser.parse_args()


def load_and_process(train_path: str, val_path: str):
    """Runs the full cleaning/feature-engineering/scaling/resampling pipeline.
    The scaler is fit on train only and reused (transform-only) on val, so
    both go through identical scaling."""
    train_df = load_data(train_path)
    val_df = load_data(val_path)

    train_df = clean_data(train_df)
    train_df = prepare_data(train_df)
    val_df = clean_data(val_df)
    val_df = prepare_data(val_df)

    train_df, scaler = scale_data(train_df, fit=True)
    val_df, _ = scale_data(val_df, fit=False, scaler=scaler)

    x_train, y_train = split_features_target(train_df)
    x_val, y_val = split_features_target(val_df)

    # SMOTE on training data only, after scaling - val must stay untouched
    # so it still reflects the real (imbalanced) class distribution.
    x_train_resampled, y_train_resampled = resample_training_data(x_train, y_train)

    return x_train_resampled, y_train_resampled, x_val, y_val, scaler


def train_logistic_regression(x_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)
    return model


def train_random_forest(x_train, y_train, x_val, y_val):
    """Manual grid search over max_depth [3-10] and n_estimators [5-50],
    evaluated on the real (non-resampled) validation set - NOT via
    GridSearchCV's internal cross-validation, since that would train and
    evaluate on the SMOTE-resampled (partially synthetic) data instead.
    Uses steps to keep the search fast."""
    best_f1 = -1
    best_params = None
    best_model = None

    for depth in range(3, 11, 2):        # 3, 5, 7, 9
        for n_est in range(5, 51, 10):   # 5, 15, 25, 35, 45
            model = RandomForestClassifier(
                max_depth=depth, n_estimators=n_est, random_state=42
            )
            model.fit(x_train, y_train)

            y_proba = model.predict_proba(x_val)[:, 1]
            _, f1 = find_best_threshold(y_val, y_proba)

            if f1 > best_f1:
                best_f1 = f1
                best_params = (depth, n_est)
                best_model = model

    print(f"Best RF params: max_depth={best_params[0]}, n_estimators={best_params[1]}, "
          f"val F1={best_f1:.4f}")
    return best_model, best_params

def train_nn(x_train, y_train):
    nn_model = MLPClassifier(hidden_layer_sizes=(30,20), max_iter=300, random_state=42, early_stopping=True )
    nn_model.fit(x_train, y_train)
    return nn_model

# check this model
def train_XGBClassifier(x_train, y_train, x_val, y_val):
    best_f1 = -1
    best_model = None
    best_params = None

    for depth in range(3, 11, 2):
        for n_est in range(50, 201, 50):
            model = XGBClassifier(
                n_estimators=n_est, max_depth=depth, learning_rate=0.1,
                random_state=42, eval_metric='logloss'
            )
            model.fit(x_train, y_train)

            y_proba = model.predict_proba(x_val)[:, 1]
            _, f1 = find_best_threshold(y_val, y_proba)

            if f1 > best_f1:
                best_f1 = f1
                best_params = (depth, n_est)
                best_model = model

    print(f"Best XGB params: max_depth={best_params[0]}, n_estimators={best_params[1]}, F1={best_f1:.4f}")
    return best_model

def train_voting(x_train, y_train, x_val, y_val):
    """Combines a fresh Logistic Regression with the best tuned Random
    Forest, using soft voting (averages predicted probabilities) so we can
    still search over thresholds afterward - hard voting would only give us
    a final 0/1 label with no probability to threshold-tune."""
    lr_model = train_logistic_regression(x_train, y_train)
    rf_model, _ = train_random_forest(x_train, y_train, x_val, y_val)

    model = VotingClassifier(
        estimators=[("lr", lr_model), ("rf", rf_model)],
        voting="soft",
    )
    model.fit(x_train, y_train)
    return model


def main():
    args = parse_args()

    x_train, y_train, x_val, y_val, scaler = load_and_process(args.train_path, args.val_path)

    if args.model == "lr":
        model = train_logistic_regression(x_train, y_train)
    elif args.model == "rf":
        model, _ = train_random_forest(x_train, y_train, x_val, y_val)
    elif args.model == "voting":
        model = train_voting(x_train, y_train, x_val, y_val)
    elif args.model == "nn":

        model = train_nn(x_train, y_train)
    elif args.model == "XGBClassifier":
        model = train_XGBClassifier(x_train, y_train, x_val, y_val)
    else:
        raise ValueError(f"Unknown model type: {args.model}")

    # --- evaluate on validation set ---
    y_proba = model.predict_proba(x_val)[:, 1]
    best_threshold, best_f1 = find_best_threshold(y_val, y_proba)
    pr_auc = compute_pr_auc(y_val, y_proba)

    y_pred_at_best = (y_proba >= best_threshold).astype(int)
    f1, precision, recall = compute_metrics(y_val, y_pred_at_best)

    print(f"\n=== {args.model.upper()} — Validation Results ===")
    print(f"Best threshold : {best_threshold:.3f}")
    print(f"F1             : {f1:.4f}")
    print(f"Precision      : {precision:.4f}")
    print(f"Recall         : {recall:.4f}")
    print(f"PR-AUC         : {pr_auc:.4f}")

    # --- save model + threshold + scaler ---
    model_dict = {
        "model": model,
        "threshold": best_threshold,
        "scaler": scaler,
    }

    with open(args.output, "wb") as f:
        pickle.dump(model_dict, f)

    print(f"\n Model saved to {args.output}")


if __name__ == "__main__":
    main()