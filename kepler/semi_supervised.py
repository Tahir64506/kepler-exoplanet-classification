"""Kepler OEL Phase 2, step 3: semi-supervised EM (Lab 10).

Each class (false positive, planet) is a mixture of K Gaussians.
Labeled rows may only belong to the Gaussians of their own class.
Unlabeled rows (the other training rows and the CANDIDATE rows) may belong to any Gaussian; EM estimates how much.
Assumption: the unlabeled rows come from the same two classes as the labeled rows.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_prep import SEED, DataLoader, Preprocessor

FRACTIONS = [0.10, 0.20, 0.50]
SEEDS = range(5)  # five different random choices of which labels are kept


class SemiSupervisedEM:
    def __init__(self, k=2, reg=1e-2, max_iter=200, tol=1e-5):
        self.k, self.reg, self.max_iter, self.tol = k, reg, max_iter, tol

    def fit(self, X, y, X_unlabeled=None):
        n_comp = 2 * self.k
        # start: one GaussianMixture per class, labeled rows only
        R_lab = np.zeros((len(X), n_comp))
        for c in (0, 1):
            gm = GaussianMixture(self.k, reg_covar=self.reg, random_state=SEED).fit(X[y == c])
            R_lab[y == c, c * self.k:(c + 1) * self.k] = gm.predict_proba(X[y == c])
        self._m_step(X, R_lab)
        if X_unlabeled is None:  # supervised version of the same model
            return self

        allowed = np.zeros((len(X), n_comp), bool)
        for c in (0, 1):
            allowed[y == c, c * self.k:(c + 1) * self.k] = True
        X_all, previous = np.vstack([X, X_unlabeled]), -np.inf
        for self.n_iter in range(1, self.max_iter + 1):
            # E-step
            lp_lab = np.where(allowed, self._log_joint(X), -np.inf)
            lp_un = self._log_joint(X_unlabeled)
            norm_lab = logsumexp(lp_lab, axis=1, keepdims=True)
            norm_un = logsumexp(lp_un, axis=1, keepdims=True)
            R = np.vstack([np.exp(lp_lab - norm_lab), np.exp(lp_un - norm_un)])
            # M-step
            self._m_step(X_all, R)
            ll = (norm_lab.sum() + norm_un.sum()) / len(X_all)
            if abs(ll - previous) < self.tol:
                break
            previous = ll
        return self

    def _m_step(self, X, R):
        Nk = R.sum(axis=0) + 1e-10
        self.weights = Nk / Nk.sum()
        self.means = (R.T @ X) / Nk[:, None]
        self.covs = []
        for j in range(R.shape[1]):
            d = X - self.means[j]
            self.covs.append((R[:, j, None] * d).T @ d / Nk[j]
                             + self.reg * np.eye(X.shape[1]))

    def _log_joint(self, X):
        return np.column_stack([
            np.log(w) + multivariate_normal.logpdf(X, m, S)
            for w, m, S in zip(self.weights, self.means, self.covs)])

    def predict_proba(self, X):
        lp = self._log_joint(X)
        return np.exp(logsumexp(lp[:, self.k:], axis=1) - logsumexp(lp, axis=1))


def choose_settings(X, y):
    """Pick K and covariance smoothing by CV on the labeled rows only."""
    best = None
    for k in (1, 2, 3, 4, 6):
        for reg in (1e-2, 1e-1):
            f1 = np.mean([
                f1_score(y[va], SemiSupervisedEM(k, reg).fit(X[tr], y[tr])
                         .predict_proba(X[va]) >= 0.5)
                for tr, va in StratifiedKFold(5, shuffle=True,
                                              random_state=SEED).split(X, y)])
            if best is None or f1 > best[0]:
                best = (f1, k, reg)
    return best[1], best[2]


if __name__ == "__main__":
    loader = DataLoader()
    X_train, X_test, y_train, y_test, X_cand = loader.split(loader.load())
    prep = Preprocessor()  # uses feature values only, no labels
    Xtr = prep.fit_transform(X_train).to_numpy()
    Xte, Xu = prep.transform(X_test).to_numpy(), prep.transform(X_cand).to_numpy()
    ytr, yte = y_train.to_numpy(), y_test.to_numpy()

    rows = []
    for frac in FRACTIONS:
        for seed in SEEDS:
            Xl, X_hidden, yl, _ = train_test_split(Xtr, ytr, train_size=frac,
                                            stratify=ytr, random_state=seed)
            k, reg = choose_settings(Xl, yl)
            for name, unl in [("Supervised (same labels)", None),
                              ("Semi-supervised EM", np.vstack([X_hidden, Xu]))]:
                model = SemiSupervisedEM(k, reg).fit(Xl, yl, unl)
                p = model.predict_proba(Xte)
                rows.append({"labels": f"{int(frac * 100)}%", "n_labeled": len(yl),
                             "seed": seed, "model": name, "k": k, "reg": reg,
                             "accuracy": accuracy_score(yte, p >= 0.5),
                             "precision": precision_score(yte, p >= 0.5),
                             "recall": recall_score(yte, p >= 0.5),
                             "f1": f1_score(yte, p >= 0.5),
                             "roc_auc": roc_auc_score(yte, p)})
            print(f"labels={frac:.0%} seed={seed} k={k} reg={reg} "
                  f"F1 sup={rows[-2]['f1']:.4f} semi={rows[-1]['f1']:.4f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv("em_all_runs.csv", index=False)
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    summary = res.groupby(["labels", "model"], sort=False)[["n_labeled"] + cols].mean()
    summary["f1_std"] = res.groupby(["labels", "model"], sort=False).f1.std()
    summary.to_csv("em_summary.csv")
    print("\n" + summary.round(4).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, metric, title in [(ax[0], "f1", "F1"), (ax[1], "roc_auc", "ROC-AUC")]:
        for name, style in [("Supervised (same labels)", "o--"), ("Semi-supervised EM", "s-")]:
            g = res[res.model == name].groupby("labels", sort=False)[metric]
            a.errorbar(g.mean().index, g.mean(), yerr=g.std(), fmt=style,
                       capsize=4, label=name)
        a.set(title=f"Test {title} (mean of 5 runs)", xlabel="Training labels used", ylabel=title)
        a.grid(alpha=0.3)
        a.legend()
    plt.tight_layout()
    plt.savefig("em_comparison.png", dpi=160)
