"""Kepler OEL Phase 2, step 2: six classifiers, 5-fold CV, one final test score."""
import json
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import keras
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from data_prep import SEED, DataLoader, Preprocessor

BALANCING = ["none", "class_weight", "oversample", "undersample"]


def balance(X, y, method):
    """Returns X, y and sample weights. Used on training rows only."""
    if method == "class_weight":
        return X, y, compute_sample_weight("balanced", y)
    if method in ("oversample", "undersample"):
        rng = np.random.default_rng(SEED)
        groups = [np.flatnonzero(y == c) for c in (0, 1)]
        pick = max if method == "oversample" else min
        n = pick(len(g) for g in groups)
        idx = []
        for g in groups:
            if method == "undersample":
                idx.append(rng.choice(g, n, replace=False))
            else:  # keep every row, add random copies of the smaller class
                idx.append(np.r_[g, rng.choice(g, n - len(g), replace=True)])
        idx = rng.permutation(np.concatenate(idx))
        X, y = X[idx], y[idx]
    return X, y, np.ones(len(y))


class Classifier(ABC):
    def __init__(self, **params):
        self.params = params

    def fit(self, X, y, method):
        Xb, yb, w = balance(X, y, method)
        self.model = self.build().fit(Xb, yb, sample_weight=w)
        return self

    @abstractmethod
    def build(self): ...

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X):
        return self.model.predict(X)


class DecisionTree(Classifier):
    def build(self):
        return DecisionTreeClassifier(criterion="entropy", random_state=SEED, **self.params)


class NaiveBayes(Classifier):
    def build(self):
        return GaussianNB(**self.params)


class SVM(Classifier):
    def build(self):
        return SVC(**self.params)

    def score(self, X):  # distance from the boundary, enough for ROC-AUC
        return self.model.decision_function(X)


class Bagging(Classifier):
    def build(self):
        tree = DecisionTreeClassifier(criterion="entropy", max_depth=self.params["depth"])
        return BaggingClassifier(tree, n_estimators=self.params["n_estimators"],
                                 random_state=SEED)


class AdaBoost(Classifier):
    def build(self):
        return AdaBoostClassifier(DecisionTreeClassifier(criterion="entropy", max_depth=self.params["depth"]),
                                  n_estimators=self.params["n_estimators"],
                                  random_state=SEED)


class NeuralNet(Classifier):
    def fit(self, X, y, method):
        keras.utils.set_random_seed(SEED)
        # early-stopping rows are taken out BEFORE balancing, so no copies leak
        Xf, Xv, yf, yv = train_test_split(X, y, test_size=0.1, stratify=y,
                                          random_state=SEED)
        Xf, yf, w = balance(Xf, yf, method)
        layers = [keras.layers.Input((X.shape[1],))]
        for units in self.params["layers"]:
            layers += [keras.layers.Dense(units, activation="relu"),
                       keras.layers.Dropout(0.2)]
        layers.append(keras.layers.Dense(1, activation="sigmoid"))
        self.model = keras.Sequential(layers)
        self.model.compile(optimizer="adam", loss="binary_crossentropy")
        self.model.fit(Xf, yf, sample_weight=w, validation_data=(Xv, yv),
                       epochs=150, batch_size=64, verbose=0,
                       callbacks=[keras.callbacks.EarlyStopping(
                           patience=15, restore_best_weights=True)])
        return self

    def build(self):
        return None

    def score(self, X):
        return self.model(X.astype("float32"), training=False).numpy().ravel()

    def predict(self, X):
        return (self.score(X) >= 0.5).astype(int)


# the grids listed in Procedure / Methodology, steps 6 to 8
CONFIGS = [
    *[("Decision Tree", DecisionTree,
       {"max_depth": d, "ccp_alpha": a, "min_samples_leaf": m})
      for d in (3, 5, 10, None) for a in (0.0, 0.0005, 0.001, 0.002) for m in (1, 5, 20)],
    *[("Naive Bayes", NaiveBayes, {"var_smoothing": v}) for v in (1e-9, 1e-3, 1e-1, 1.0)],
    *[("Neural Network", NeuralNet, {"layers": l}) for l in ((32, 16), (64, 32))],
    *[("SVM linear", SVM, {"kernel": "linear", "C": c}) for c in (0.1, 1, 10, 100)],
    *[("SVM RBF", SVM, {"kernel": "rbf", "C": c, "gamma": g})
      for c in (0.1, 1, 10, 100) for g in (0.01, 0.1, 1, 10)],
    *[("Bagging", Bagging, {"n_estimators": n, "depth": d})
      for n in (10, 50, 100) for d in (5, None)],
    *[("AdaBoost", AdaBoost, {"n_estimators": n, "depth": d})
      for n in (10, 50, 100) for d in (1, 2, 3)],
]


def build_best(X, y):
    """Train the model that won cross-validation (saved in best_model.json)."""
    with open("best_model.json") as f:
        best = json.load(f)
    name, cls, params = CONFIGS[best["config"]]
    return cls(**params).fit(X, y, best["balancing"]), name


def run_one(cls, params, method, folds):
    scores = []
    for Xt, yt, Xv, yv in folds:
        model = cls(**params).fit(Xt, yt, method)
        m = Evaluator.metrics(model, Xv, yv)
        m["train_f1"] = f1_score(yt, model.predict(Xt))
        scores.append(m)
    m = pd.DataFrame(scores)
    return {**m.mean().to_dict(), "f1_std": m.f1.std()}


class Evaluator:
    @staticmethod
    def metrics(model, X, y):
        pred = model.predict(X)
        return {"precision": precision_score(y, pred), "recall": recall_score(y, pred),
                "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, model.score(X))}

    def cross_validate(self, X_raw, y):
        folds = []
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_raw, y):
            prep = Preprocessor()  # refitted inside every fold
            folds.append((prep.fit_transform(X_raw.iloc[tr]).to_numpy(), y[tr],
                          prep.transform(X_raw.iloc[va]).to_numpy(), y[va]))
        jobs = [(i, method) for i in range(len(CONFIGS)) for method in BALANCING]
        nn = [j for j in jobs if CONFIGS[j[0]][1] is NeuralNet]
        other = [j for j in jobs if CONFIGS[j[0]][1] is not NeuralNet]
        # scikit-learn models run on all cores; Keras runs in this process
        done = Parallel(n_jobs=-1, verbose=1)(
            delayed(run_one)(CONFIGS[i][1], CONFIGS[i][2], m, folds) for i, m in other)
        done += [run_one(CONFIGS[i][1], CONFIGS[i][2], m, folds) for i, m in nn]
        rows = [{"config": i, "model": CONFIGS[i][0], "balancing": m,
                 "params": str(CONFIGS[i][2]), **r}
                for (i, m), r in zip(other + nn, done)]
        return pd.DataFrame(rows)


if __name__ == "__main__":
    loader = DataLoader()
    X_train, X_test, y_train, y_test, _ = loader.split(loader.load())
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()

    ev = Evaluator()
    results = ev.cross_validate(X_train, y_train)
    results.to_csv("cv_all_results.csv", index=False)
    best_each = results.loc[results.groupby("model").f1.idxmax()].sort_values("f1", ascending=False)
    best_each.to_csv("cv_best_per_model.csv", index=False)
    print("\nBest setting per model (cross-validation):")
    print(best_each.to_string(index=False, float_format="%.4f"))
    print("\nMean over all settings, by balancing method:")
    print(results.groupby("balancing")[["precision", "recall", "f1", "roc_auc"]].mean().round(4))

    top = best_each.iloc[0]
    with open("best_model.json", "w") as f:
        json.dump({"config": int(top.config), "balancing": top.balancing}, f)
    name, cls, params = CONFIGS[int(top.config)]
    prep = Preprocessor()
    Xtr, Xte = prep.fit_transform(X_train).to_numpy(), prep.transform(X_test).to_numpy()
    model = cls(**params).fit(Xtr, y_train, top.balancing)
    test = ev.metrics(model, Xte, y_test)
    print(f"\nTEST ({name}, {top.balancing}, {params}):",
          {k: round(v, 4) for k, v in test.items()})

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, model.predict(Xte), display_labels=["False positive", "Planet"],
        cmap="Blues", ax=ax[0], colorbar=False)
    ax[0].set_title(f"Confusion matrix, test set ({name})")
    RocCurveDisplay.from_predictions(y_test, model.score(Xte), name=name, ax=ax[1])
    ax[1].plot([0, 1], [0, 1], "--", color="grey")
    ax[1].set_title("ROC curve, test set")
    plt.tight_layout()
    plt.savefig("test_results.png", dpi=160)
    pd.DataFrame([{"model": name, "balancing": top.balancing, "params": str(params),
                   **test}]).to_csv("test_scores.csv", index=False)

    plt.figure(figsize=(8, 4.2))
    b = best_each.iloc[::-1]
    plt.barh(b.model, b.f1, xerr=b.f1_std, color="#2e5fa3", capsize=3)
    for i, v in enumerate(b.f1):
        plt.text(v + 0.025, i, f"{v:.3f}", va="center")
    plt.xlim(0.5, 1.0)
    plt.xlabel("Cross-validated F1 score (bars show fold spread)")
    plt.title("Model comparison, best setting of each (5-fold CV)")
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=160)
