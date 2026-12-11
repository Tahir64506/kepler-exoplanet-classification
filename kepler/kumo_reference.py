"""Kepler OEL Phase 2, extra step: NVIDIA Kumo Tabular as a reference model.

Needs a GPU and access to Hugging Face (for example Google Colab with a GPU runtime):
    pip install structured-data-models
    python kumo_reference.py
Put data_prep.py, kumo_plots.py and the CSV file in the same folder.
It prints the four scores and saves kumo_test_predictions.csv and kumo_test_results.png.
Kumo's output changes slightly between runs, so the saved CSV is the record to quote.
Weights license: OpenMDW-1.1 (huggingface.co/nvidia/Kumo-Tabular).
"""
import pandas as pd
import torch
import sdm
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from data_prep import FEATURES, DataLoader

SIZE = "small"  # "small", "medium" or "large"


def run(model, X_train, y_train, X_test, device):
    train = X_train.astype("float32").assign(target=y_train.to_numpy())
    stypes = sdm.infer_stypes(
        train, overrides={**{c: "numerical" for c in FEATURES}, "target": "categorical"})
    context = sdm.TableTensor.from_pandas(df=train, stypes=stypes, device=device)
    query = sdm.TableTensor.from_pandas(
        df=X_test.astype("float32"), stypes={c: "numerical" for c in FEATURES},
        device=device)
    with torch.inference_mode():
        pred = model(x_context=context.drop_columns("target"),
                     y_context=context[:, "target"], x_query=query,
                     num_estimators=8)
    return pred.to_pandas()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = DataLoader()
    # same split as the other models; Kumo takes raw features, missing values included
    X_train, X_test, y_train, y_test, _ = loader.split(loader.load())
    model = sdm.models.KumoTabular(task="classification", size=SIZE, device=device)
    out = run(model, X_train, y_train, X_test, device)
    prob = out["1"].to_numpy()  # column "1" = planet
    pred = prob >= 0.5
    for name, value in [("precision", precision_score(y_test, pred)),
                        ("recall", recall_score(y_test, pred)),
                        ("f1", f1_score(y_test, pred)),
                        ("roc_auc", roc_auc_score(y_test, prob))]:
        print(f"{name}: {value:.4f}")
    pd.DataFrame({"y_true": y_test.to_numpy(), "probability": prob}).to_csv(
        "kumo_test_predictions.csv", index=False)
    from kumo_plots import save_charts
    save_charts(y_test.to_numpy(), prob)
