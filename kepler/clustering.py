"""Kepler OEL Phase 2, step 4: group CONFIRMED planets (k-means, hierarchical, SOM)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from minisom import MiniSom
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from data_prep import SEED, DataLoader

COLS = ["koi_period", "koi_prad", "koi_teq", "koi_insol"]
NAMES = ["Orbital period (days)", "Radius (Earth = 1)", "Temperature (K)",
         "Insolation (Earth = 1)"]
COLORS = plt.cm.tab10.colors


class ClusterAnalyzer:
    def __init__(self, df):
        planets = df[df.koi_disposition == "CONFIRMED"]
        self.n_confirmed = len(planets)
        self.data = planets[COLS].dropna()  # no made-up values in clustering
        self.Z = StandardScaler().fit_transform(np.log10(self.data))

    def search_k(self, ks=range(2, 9)):
        rows = []
        for k in ks:
            km = KMeans(k, n_init=20, random_state=SEED).fit(self.Z)
            rows.append({"k": k, "inertia": km.inertia_,
                         "silhouette_kmeans": silhouette_score(self.Z, km.labels_)})
        self.tree = linkage(self.Z, method="ward")
        for r in rows:
            r["silhouette_hier"] = silhouette_score(
                self.Z, fcluster(self.tree, r["k"], criterion="maxclust"))
        return pd.DataFrame(rows)

    def kmeans(self, k):
        labels = KMeans(k, n_init=20, random_state=SEED).fit_predict(self.Z)
        # number the clusters from smallest to largest median radius
        order = self.data.koi_prad.groupby(labels).median().sort_values().index
        return pd.Series(labels).map({old: new for new, old in enumerate(order)}).to_numpy()

    def hierarchical(self, k):
        return fcluster(self.tree, k, criterion="maxclust") - 1

    def som(self, size=10, iterations=20000):
        som = MiniSom(size, size, self.Z.shape[1], sigma=1.5, learning_rate=0.5,
                      random_seed=SEED)
        som.pca_weights_init(self.Z)
        som.train_random(self.Z, iterations)
        return som

    def describe(self, labels):
        g = self.data.groupby(labels)
        out = g.median()
        out.insert(0, "planets", g.size())
        return out


class Visualizer:
    @staticmethod
    def choose_k(scores):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(scores.k, scores.inertia, "o-")
        ax[0].set(title="Elbow curve (k-means)", xlabel="k", ylabel="Inertia")
        ax[1].plot(scores.k, scores.silhouette_kmeans, "o-", label="k-means")
        ax[1].plot(scores.k, scores.silhouette_hier, "s--", label="Hierarchical")
        ax[1].set(title="Silhouette score (higher is better)", xlabel="k")
        ax[1].legend()
        plt.tight_layout()
        plt.savefig("cluster_choose_k.png", dpi=160)
        plt.close()

    @staticmethod
    def dendrogram(tree, k):
        plt.figure(figsize=(10, 4.5))
        cut = (tree[-k, 2] + tree[-k + 1, 2]) / 2
        dendrogram(tree, truncate_mode="lastp", p=30, color_threshold=cut)
        plt.axhline(cut, ls="--", color="grey")
        plt.title(f"Dendrogram (Ward linkage), cut into {k} clusters")
        plt.xlabel("Planets per branch (in brackets)")
        plt.ylabel("Merge distance")
        plt.tight_layout()
        plt.savefig("cluster_dendrogram.png", dpi=160)
        plt.close()

    @staticmethod
    def clusters(data, labels):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        for a, col, name in [(ax[0], "koi_period", NAMES[0]), (ax[1], "koi_teq", NAMES[2])]:
            for c in np.unique(labels):
                m = labels == c
                a.scatter(data[col][m], data.koi_prad[m], s=8, alpha=0.6,
                          color=COLORS[c], label=f"Cluster {c + 1}")
            a.set(xscale="log", yscale="log", xlabel=name, ylabel=NAMES[1])
        ax[0].legend()
        ax[1].set_xticks([200, 500, 1000, 2000, 4000], ["200", "500", "1000", "2000", "4000"])
        ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        fig.suptitle("Confirmed planets, coloured by k-means cluster")
        plt.tight_layout()
        plt.savefig("cluster_scatter.png", dpi=160)
        plt.close()

    @staticmethod
    def som(som, Z, labels):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
        im = ax[0].imshow(som.distance_map().T, origin="lower", cmap="bone_r")
        ax[0].set_title("SOM U-matrix (dark = boundary)")
        fig.colorbar(im, ax=ax[0], shrink=0.8)
        rng = np.random.default_rng(SEED)
        pos = np.array([som.winner(z) for z in Z]) + rng.uniform(-0.35, 0.35, (len(Z), 2))
        for c in np.unique(labels):
            ax[1].scatter(*pos[labels == c].T, s=6, color=COLORS[c], label=f"Cluster {c + 1}")
        ax[1].set_title("Planets on the SOM, coloured by k-means")
        ax[1].set_aspect("equal")
        ax[1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
        plt.tight_layout()
        plt.savefig("cluster_som.png", dpi=160)
        plt.close()


if __name__ == "__main__":
    ca = ClusterAnalyzer(DataLoader().load())
    print(f"Confirmed planets: {ca.n_confirmed}, used: {len(ca.data)}")
    scores = ca.search_k()
    print(scores.round(3).to_string(index=False))
    k = int(scores.k[scores.silhouette_kmeans.idxmax()])
    print("Best k by silhouette:", k)
    for kk in sorted({k, 3, 4}):
        km, hc = ca.kmeans(kk), ca.hierarchical(kk)
        print(f"\nk={kk}: agreement k-means vs hierarchical (ARI) = {adjusted_rand_score(km, hc):.3f}")
        print(ca.describe(km).round(2).to_string())
    scores.to_csv("cluster_k_scores.csv", index=False)

    # Final choice: k=4. Silhouette prefers k=2, but 4 is second best and
    # separates the giant planets, which k=2 and k=3 do not.
    K = 4
    labels = ca.kmeans(K)
    ca.describe(labels).rename(index=lambda c: c + 1).to_csv("cluster_summary.csv",
                                                            index_label="cluster")
    som = ca.som()
    print(f"\nSOM quantization error: {som.quantization_error(ca.Z):.3f}")
    print("Hierarchical, k=4:")
    print(ca.describe(ca.hierarchical(K)).round(2).to_string())
    viz = Visualizer()
    viz.choose_k(scores)
    viz.dendrogram(ca.tree, K)
    viz.clusters(ca.data, labels)
    viz.som(som, ca.Z, labels)
