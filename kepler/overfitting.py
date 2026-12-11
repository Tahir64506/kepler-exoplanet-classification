"""Overfitting control (Lab 11): training score against 5-fold validation score."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.model_selection import StratifiedKFold, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from data_prep import SEED, DataLoader, Preprocessor


class Pre(Preprocessor):  # wrapper so scikit-learn can refit it inside each fold
    def get_params(self, deep=True):
        return {"skew_limit": self.skew_limit}

    def set_params(self, **p):
        self.__dict__.update(p)
        return self

    def __sklearn_tags__(self):
        from sklearn.base import BaseEstimator
        return BaseEstimator.__sklearn_tags__(self)


loader = DataLoader()
X, _, y, _, _ = loader.split(loader.load())
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def tree(**kw):
    return DecisionTreeClassifier(criterion="entropy", random_state=SEED, **kw)


STUDIES = [
    ("Tree depth", tree(), "max_depth", [3, 5, 10, None]),
    ("Tree ccp_alpha", tree(), "ccp_alpha", [0, 0.0005, 0.001, 0.002, 0.005]),
    ("Tree min_samples_leaf", tree(), "min_samples_leaf", [1, 5, 10, 20, 50]),
    ("Bagging: number of trees", BaggingClassifier(tree(), random_state=SEED),
     "n_estimators", [10, 50, 100]),
    ("AdaBoost (depth 3): number of trees",
     AdaBoostClassifier(tree(max_depth=3), random_state=SEED), "n_estimators", [10, 50, 100]),
]
rows = []
fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
for ax, (title, model, param, values) in zip(axes.ravel(), STUDIES):
    pipe = make_pipeline(Pre(), model)
    step = pipe.steps[1][0]
    tr, va = validation_curve(pipe, X, y, param_name=f"{step}__{param}",
                              param_range=values, cv=cv, scoring="f1", n_jobs=-1)
    labels = [str(v) for v in values]
    ax.plot(labels, tr.mean(1), "o--", label="Training")
    ax.plot(labels, va.mean(1), "s-", label="Validation")
    ax.set(title=title, ylabel="F1", ylim=(0.78, 1.01))
    ax.grid(alpha=0.3)
    rows += [{"study": title, "value": v, "train_f1": a, "val_f1": b}
             for v, a, b in zip(labels, tr.mean(1), va.mean(1))]
axes[0, 0].legend()
axes[1, 2].axis("off")
plt.tight_layout()
plt.savefig("overfitting.png", dpi=160)
out = pd.DataFrame(rows)
out.to_csv("overfitting.csv", index=False)
print(out.round(4).to_string(index=False))
