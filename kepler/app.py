"""Kepler OEL demo. Run with:  streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

from clustering import COLS, ClusterAnalyzer
from data_prep import FEATURES, DataLoader, Preprocessor
from models import NeuralNet

LABELS = {
    "koi_period": "Orbital period (days)", "koi_duration": "Transit duration (hours)",
    "koi_depth": "Transit depth (ppm)", "koi_prad": "Planet radius (Earth = 1)",
    "koi_teq": "Equilibrium temperature (K)", "koi_insol": "Insolation (Earth = 1)",
    "koi_model_snr": "Signal-to-noise ratio", "koi_steff": "Star temperature (K)",
    "koi_slogg": "Star surface gravity (log g)", "koi_srad": "Star radius (Sun = 1)",
    "koi_impact": "Impact parameter", "koi_kepmag": "Kepler magnitude",
}
GROUPS = ["Hot super-Earths", "Warm sub-Neptunes",
          "Cooler, long-period sub-Neptunes", "Hot giants"]

st.set_page_config(page_title="Kepler Exoplanet Classifier", layout="wide")


@st.cache_resource(show_spinner="Training the neural network (first run only)...")
def load_everything():
    loader = DataLoader()
    df = loader.load()
    X_train, _, y_train, _, X_cand = loader.split(df)
    prep = Preprocessor()
    Xtr = prep.fit_transform(X_train).to_numpy()
    model = NeuralNet(layers=(64, 32)).fit(Xtr, y_train.to_numpy(), "undersample")

    ranking = df.loc[X_cand.index, ["kepoi_name"] + COLS].copy()
    ranking["planet_probability"] = model.score(prep.transform(X_cand).to_numpy())
    ranking["missing_features"] = X_cand.isna().sum(axis=1)
    ranking = ranking.sort_values("planet_probability", ascending=False)

    ca = ClusterAnalyzer(df)
    labels = ca.kmeans(4)
    logs = np.log10(ca.data)
    mean, std = logs.mean(), logs.std(ddof=0)
    centres = np.array([ca.Z[labels == c].mean(axis=0) for c in range(4)])
    groups = ca.describe(labels)
    groups.insert(0, "group", GROUPS)
    return df, prep, model, ranking, groups, centres, mean, std


df, prep, model, ranking, groups, centres, mean, std = load_everything()

st.title("Kepler Exoplanet Candidate Classifier")
st.caption("ML Lab (AIC 221-L) open-ended lab: Fasih Asim, Hamza Raheel, Tahir Ali, Yousuf Aamir. Data: NASA Exoplanet Archive.")
tab_predict, tab_rank, tab_groups, tab_results = st.tabs(
    ["Predict", "Candidate ranking", "Planet groups", "Model results"])

with tab_predict:
    names = df.kepoi_name.tolist()
    pick = st.selectbox("Load a Kepler object (you can edit the values below)", names)
    row = df[df.kepoi_name == pick].iloc[0]
    st.write(f"NASA label for {pick}: **{row.koi_disposition}**")
    values, cols = {}, st.columns(3)
    for i, f in enumerate(FEATURES):
        start = None if pd.isna(row[f]) else float(row[f])
        # the key includes the object name, so a new object refills the boxes
        values[f] = cols[i % 3].number_input(
            LABELS[f], value=start, format="%.4f", key=f"{pick}_{f}",
            min_value=None if f in ("koi_slogg", "koi_kepmag") else 0.0)
    X = pd.DataFrame([values], columns=FEATURES).astype(float)
    prob = float(model.score(prep.transform(X).to_numpy())[0])
    st.metric("Model's planet probability", f"{prob:.1%}")
    if X.isna().any().any():
        st.warning("Empty boxes are filled with the training median.")
    if prob >= 0.5:
        st.success("The model classifies this as a planet.")
        if X[COLS].notna().all().all() and (X[COLS] > 0).all().all():
            z = ((np.log10(X[COLS]) - mean) / std).to_numpy()
            nearest = int(np.linalg.norm(centres - z, axis=1).argmin())
            st.write(f"Closest planet group: **{GROUPS[nearest]}**")
    else:
        st.error("The model classifies this as a false positive.")
    st.caption("This is a model's estimate, not a confirmation. Many of these objects "
               "were used in training, so loading one is a demonstration, not a test.")

with tab_rank:
    st.write("CANDIDATE objects ranked by the model. They have no true label, "
             "so this ranking cannot be scored.")
    low = st.slider("Minimum probability", 0.0, 1.0, 0.9, 0.05)
    shown = ranking[ranking.planet_probability >= low]
    st.write(f"{len(shown)} candidates")
    st.dataframe(shown, hide_index=True)
    st.download_button("Download as CSV", shown.to_csv(index=False), "ranking.csv")

with tab_groups:
    st.write("K-means groups of confirmed planets (median values). "
             "The borders between groups are approximate.")
    st.dataframe(groups, hide_index=True)
    for img in ["cluster_scatter.png", "cluster_dendrogram.png",
                "cluster_som.png", "cluster_choose_k.png"]:
        st.image(img)

with tab_results:
    st.subheader("5-fold cross-validation, best setting per model")
    st.dataframe(pd.read_csv("cv_best_per_model.csv"), hide_index=True)
    st.subheader("Neural network on the test set")
    st.image("test_results.png")
    st.subheader("Overfitting control")
    st.image("overfitting.png")
    st.subheader("Semi-supervised EM")
    st.dataframe(pd.read_csv("em_summary.csv"), hide_index=True)
    st.image("em_comparison.png")
