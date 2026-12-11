"""Methodology step 2: class counts, missing values, histograms, period vs radius."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clustering import ClusterAnalyzer, COLORS
from data_prep import FEATURES, DataLoader

df = DataLoader().load()
counts = df.koi_disposition.value_counts()
print(counts, "\nDuplicate rows:", df.duplicated().sum())
print(df[FEATURES].isna().sum())

order = ["CONFIRMED", "FALSE POSITIVE", "CANDIDATE"]
colors = ["#2a78d6", "#e8662f", "#1baf7a"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
bars = ax[0].bar(["Confirmed", "False\npositive", "Candidate"], counts[order], color=colors)
ax[0].bar_label(bars, fmt="{:,.0f}")
ax[0].set(title="Class balance (koi_disposition)", ylabel="Number of KOIs")
for name, c in zip(order, colors):
    d = df[df.koi_disposition == name]
    ax[1].scatter(d.koi_period, d.koi_prad, s=4, alpha=0.35, color=c, label=name.title())
ax[1].set(xscale="log", yscale="log", title="Period vs radius by class",
          xlabel="Orbital period (days)", ylabel="Planet radius (Earth radii)")
ax[1].legend(markerscale=3)
plt.tight_layout()
plt.savefig("data_overview.png", dpi=200)

fig, axes = plt.subplots(3, 4, figsize=(11, 6.5))
for a, f in zip(axes.ravel(), FEATURES):
    v = df[f].dropna()
    logx = v.skew() > 2 and v.min() >= 0
    a.hist(np.log10(v + 1) if logx else v, bins=40, color="#2e5fa3")
    a.set_title(f + (" (log scale)" if logx else ""), fontsize=9)
    a.tick_params(labelsize=7)
plt.tight_layout()
plt.savefig("histograms.png", dpi=170)

ca = ClusterAnalyzer(df)
scores, labels = ca.search_k(), ca.kmeans(4)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
for c, n in enumerate(["Hot super-Earths", "Warm sub-Neptunes",
                       "Cooler sub-Neptunes", "Hot giants"]):
    m = labels == c
    ax[0].scatter(ca.data.koi_period[m], ca.data.koi_prad[m], s=5, alpha=0.5,
                  color=COLORS[c], label=n)
ax[0].set(xscale="log", yscale="log", title="Planet groups found by k-means (k = 4)",
          xlabel="Orbital period (days)", ylabel="Planet radius (Earth radii)")
ax[0].legend(markerscale=2, fontsize=8)
ax[1].plot(scores.k, scores.inertia, "o-")
ax[1].set(title="Elbow curve", xlabel="Number of clusters (k)", ylabel="Inertia")
plt.tight_layout()
plt.savefig("planet_groups.png", dpi=200)
