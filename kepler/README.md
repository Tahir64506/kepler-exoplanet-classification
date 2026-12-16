# Kepler exoplanet candidate classification and planet-type grouping

ML Lab AIC 221-L open-ended lab, Iqra University.
Group: Fasih Asim, Hamza Raheel, Tahir Ali, Yousuf Aamir.
Instructor: Sir Sartaj Ahmed.

## What is in this folder

| File | What it does |
|---|---|
| `cumulative_2026.12.05_11.56.02.csv` | NASA Kepler KOI cumulative table (9,564 rows). Loaded with `comment='#'`. |
| `data_prep.py` | `DataLoader` (load, label, stratified 80/20 split with seed 42) and `Preprocessor` (log1p, median imputation, scaling, fitted on training rows only). |
| `data_check.py` | Class counts, missing values, histograms and the data overview chart. |
| `models.py` | `Classifier` and its six subclasses, the balancing methods and `Evaluator` (5-fold cross-validation, test scoring). |
| `overfitting.py` | Training against validation F1 as tree and ensemble settings change. |
| `semi_supervised.py` | `SemiSupervisedEM`, our own EM loop started from a Gaussian mixture. |
| `clustering.py` | `ClusterAnalyzer` (k-means, hierarchical, SOM) and `Visualizer`. |
| `rank_candidates.py` | Planet probability for every CANDIDATE row. |
| `experiment.py` | Runs every step above in order. |
| `app.py` | Streamlit page that shows the results. |
| `Kepler_OEL_Colab.ipynb` | The whole project in one Google Colab notebook, ending in a Gradio demo (same four tabs as `app.py`). |
| `kumo_reference.py`, `kumo_plots.py` | Extra reference run with NVIDIA Kumo Tabular (needs a GPU, see below). |
| `best_model.json` | The setting that won cross-validation (neural network, undersampling). |
| `*.csv`, `*.png` | Saved results and charts used in the report and slides. |

## Run it

In Google Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tahir64506/kepler-exoplanet-classification/blob/main/kepler/Kepler_OEL_Colab.ipynb) (the notebook fetches the data and saved results from this repo; set `RUN_LONG = True` in its setup cell to re-run the 30-minute steps, `RUN_KUMO = True` on a GPU runtime to re-run Kumo).

On your own computer:

Python 3.10 or newer. The saved results were produced with Python 3.13, numpy 2.5, pandas 3.0, scikit-learn 1.9 and TensorFlow 2.22.

    python -m pip install -r requirements.txt
    python -m streamlit run app.py        # the demo page
    python experiment.py                  # all experiments, 30 minutes or more, overwrites the result files

Each script can also be run alone, for example `python data_check.py`.

## Main results (test split, 1,518 rows)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Neural network (best of six, chosen by cross-validation) | 0.894 | 0.949 | 0.921 | 0.980 |
| Kumo Tabular (reference, no training of our own) | 0.922 | 0.920 | 0.921 | 0.987 |

Other findings: class balancing had a small effect, semi-supervised EM scored lower than the supervised model at every label level, k-means with k=4 gives four planet groups with soft borders, and 657 of the 1,977 candidates get a planet probability of 0.5 or more.

## Kumo Tabular reference run

Kumo needs a GPU and Hugging Face access, so we ran it in Google Colab (T4 GPU). The Colab notebook runs it as step 5 when `RUN_KUMO = True`; by hand:

    pip install structured-data-models
    python kumo_reference.py

Upload `kumo_reference.py`, `kumo_plots.py`, `data_prep.py` and the CSV first. The script prints the four scores and saves `kumo_test_predictions.csv` and `kumo_test_results.png`. `python kumo_plots.py` redraws the chart from the CSV on any computer. Kumo's output changes a little between runs. The numbers in the report and slides come from the saved CSV. Weights license: OpenMDW-1.1.

## Notes on reproducing

- The split, the cross-validation folds and the scikit-learn models use fixed seeds. Re-running the SVM and AdaBoost cross-validation gives the saved scores exactly.
- The neural network can differ in the third decimal between TensorFlow versions and hardware.
- The test split was also scored in an earlier trial run with fewer settings. The same model was chosen both times.
- Candidate probabilities are not calibrated and have no true labels to be scored against.
