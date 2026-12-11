"""Kepler OEL Phase 2, step 5: rank CANDIDATE rows by the best model's planet probability.
Candidates have no true label, so this is the model's opinion and cannot be scored."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

from data_prep import FEATURES, DataLoader, Preprocessor
from models import NeuralNet

loader = DataLoader()
df = loader.load()
X_train, X_test, y_train, y_test, X_cand = loader.split(df)
prep = Preprocessor()
Xtr = prep.fit_transform(X_train).to_numpy()

# same settings that won cross-validation
model = NeuralNet(layers=(64, 32)).fit(Xtr, y_train.to_numpy(), "undersample")
print("Test F1 check:", round(f1_score(y_test, model.predict(prep.transform(X_test).to_numpy())), 4))

out = df.loc[X_cand.index, ["kepid", "kepoi_name", "koi_period", "koi_prad", "koi_teq"]].copy()
out["planet_probability"] = model.score(prep.transform(X_cand).to_numpy()).round(4)
out["missing_features"] = X_cand[FEATURES].isna().sum(axis=1)
out = out.sort_values("planet_probability", ascending=False)
out.insert(0, "rank", range(1, len(out) + 1))
out.to_csv("candidate_ranking.csv", index=False)

p = out.planet_probability
print("Candidates:", len(out))
for name, m in [(">= 0.9", p >= 0.9), ("0.5 to 0.9", (p >= 0.5) & (p < 0.9)),
                ("0.1 to 0.5", (p >= 0.1) & (p < 0.5)), ("< 0.1", p < 0.1)]:
    print(f"{name}: {m.sum()}")
print("Rows with any missing feature:", (out.missing_features > 0).sum(),
      "| with 5 or more:", (out.missing_features >= 5).sum(),
      "| of those, >= 0.5:", ((out.missing_features >= 5) & (p >= 0.5)).sum())
print("Probability of 10th, 100th:", p.iloc[9], p.iloc[99])
print(out.head(10).to_string(index=False))

plt.figure(figsize=(8, 4))
plt.hist(p, bins=20, range=(0, 1), edgecolor="white")
plt.title("Model's planet probability for the 1,977 candidates")
plt.xlabel("Planet probability")
plt.ylabel("Candidates")
plt.tight_layout()
plt.savefig("candidate_probabilities.png", dpi=160)
