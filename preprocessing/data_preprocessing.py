import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_dataset(path):

    data = pd.read_csv(path)

    # remove missing values
    data = data.replace("?", pd.NA)
    data = data.dropna()

    # convert to numeric
    data = data.apply(pd.to_numeric)

    return data


def split_features_labels(data):

    X = data.drop("target", axis=1)
    y = data["target"]

    return X, y


def normalize_features(X):

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled