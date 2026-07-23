import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


SCALED_COLUMNS = ["Amount", "Hour_of_day"]

def load_data(path):
# read data
    return pd.read_csv(path)


def clean_data(df):
    """
    Drop rows with missing Amount and log-transform Amount (right-skewed,
    per the EDA notebook).
    """
    df = df.copy()
    df.dropna(subset=["Amount"], inplace=True)
    df["Amount"] = np.log1p(df["Amount"])
    return df



def prepare_data(df):
    """
    Engineer Hour_of_day from Time and drop the now-unneeded raw Time
    column (raw seconds-since-start has no real-world meaning on its own).
    """
    df = df.copy()
    df["Hour_of_day"] = ((df["Time"] / 3600) % 24).astype(int)
    df.drop(columns=["Time"], inplace=True)
    return df


def scale_data(df , fit = True , scaler = None ):
    """
    Scale Amount and Hour_of_day.

    Pass fit=True (and no scaler) on the training set to fit a new scaler.
    Pass fit=False with the scaler returned from that call on val/test data,
    so both are scaled using the exact same statistics learned from training.
    """
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        df[SCALED_COLUMNS] = scaler.fit_transform(df[SCALED_COLUMNS])
    else:
        df[SCALED_COLUMNS] = scaler.transform(df[SCALED_COLUMNS])
    return df , scaler


"""
On data
train.csv
val.csv
test.csv
"""
def split_features_target(df, target_col='Class'):
    x = df.drop(columns=[target_col] )
    y = df[target_col]
    return x, y


def resample_training_data (x_train, y_train, random_state = 42 ):
    """
    Apply SMOTE oversampling. Call this on TRAINING data only, after
    scaling - never on validation/test data, since those must reflect the
    real (imbalanced) class distribution the model will face in production.
    """
    sm = SMOTE(random_state=random_state)
    x_resampling , y_resampling = sm.fit_resample(x_train , y_train)
    return x_resampling , y_resampling








