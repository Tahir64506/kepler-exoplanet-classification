"""Kepler OEL Phase 2, step 1: load the data, split it and preprocess it."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
CSV_FILE = "cumulative_2026.12.05_11.56.02.csv"
FEATURES = ["koi_period", "koi_duration", "koi_depth", "koi_prad", "koi_teq",
            "koi_insol", "koi_model_snr", "koi_steff", "koi_slogg",
            "koi_srad", "koi_impact", "koi_kepmag"]


class DataLoader:
    def __init__(self, path=CSV_FILE):
        self.path = path

    def load(self):
        # NASA puts column descriptions on lines starting with '#'
        return pd.read_csv(self.path, comment="#")

    def split(self, df):
        # Keeping only FEATURES drops IDs, leakage columns, errors, ra/dec etc.
        labeled = df[df.koi_disposition.isin(["CONFIRMED", "FALSE POSITIVE"])]
        candidates = df[df.koi_disposition == "CANDIDATE"]
        y = (labeled.koi_disposition == "CONFIRMED").astype(int)  # 1 = planet
        X_train, X_test, y_train, y_test = train_test_split(
            labeled[FEATURES], y, test_size=0.2, stratify=y, random_state=SEED)
        return X_train, X_test, y_train, y_test, candidates[FEATURES]


class Preprocessor:
    """Log-transform skewed columns, median imputation, standard scaling.
    Everything is learned in fit(), so fit it on training data only."""

    def __init__(self, skew_limit=2.0):
        self.skew_limit = skew_limit

    def fit(self, X, y=None):
        skew = X.skew()
        self.log_cols = [c for c in X.columns
                         if skew[c] > self.skew_limit and X[c].min() >= 0]
        Xl = self._log(X)
        self.imputer = SimpleImputer(strategy="median").fit(Xl)
        self.scaler = StandardScaler().fit(self.imputer.transform(Xl))
        return self

    def transform(self, X):
        Z = self.scaler.transform(self.imputer.transform(self._log(X)))
        return pd.DataFrame(Z, columns=X.columns, index=X.index)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def _log(self, X):
        X = X.copy()
        X[self.log_cols] = np.log1p(X[self.log_cols])
        return X


if __name__ == "__main__":
    loader = DataLoader()
    df = loader.load()
    X_train, X_test, y_train, y_test, X_cand = loader.split(df)
    prep = Preprocessor()
    train = prep.fit_transform(X_train)
    test, cand = prep.transform(X_test), prep.transform(X_cand)

    print("Raw data:", df.shape)
    for name, y in [("Train", y_train), ("Test", y_test)]:
        print(f"{name}: {len(y)} rows, planet={y.sum()}, false positive={(y == 0).sum()}")
    print("Candidates:", len(X_cand))
    print("\nSkew on training data, before and after log:")
    after = prep._log(X_train).skew()
    print(pd.DataFrame({"before": X_train.skew(), "after": after,
                        "logged": X_train.columns.isin(prep.log_cols)}).round(2))
    print("\nMissing in train / test / candidates before:",
          X_train.isna().sum().sum(), X_test.isna().sum().sum(), X_cand.isna().sum().sum())
    print("Missing after:", train.isna().sum().sum(), test.isna().sum().sum(), cand.isna().sum().sum())
    print("Train mean max abs:", round(float(train.mean().abs().max()), 6),
          "| std:", round(float(train.std(ddof=0).mean()), 6))
