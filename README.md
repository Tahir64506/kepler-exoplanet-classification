# Kepler Exoplanet Candidate Classification and Planet-Type Grouping Using Machine Learning

ML Lab AIC 221-L, Open-Ended Lab, Iqra University.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tahir64506/kepler-exoplanet-classification/blob/main/kepler/Kepler_OEL_Colab.ipynb) [![Run with Streamlit](https://img.shields.io/badge/Run%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](#on-your-own-computer)

## Group

- Fasih Asim
- Hamza Raheel
- Tahir Ali
- Yousuf Aamir

Instructor: Sir Sartaj Ahmed

## What the project does

The project works on NASA's Kepler table of objects of interest (KOI) and does three things:

1. **Classify.** Six classifiers (Decision Tree, Naive Bayes, SVM, Bagging, AdaBoost, neural network) separate confirmed planets from false positives, with four class-balancing methods compared.
2. **Group.** The confirmed planets are clustered into types using orbital period, size, temperature and insolation (k-means, hierarchical clustering and a Self-Organizing Map).
3. **Rank.** Every unresolved CANDIDATE row gets a probability of being a planet. A semi-supervised EM experiment also uses these rows as unlabeled data.

Only the table's own measurements are used. NASA's vetting columns (score, false positive flags, pipeline disposition) and `kepler_name` are removed so the models cannot copy NASA's answer.

## Main results

Test split of 1,518 rows (stratified 80/20, seed 42). The model was chosen by 5-fold cross-validation on the training split only.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Neural network (best of six, undersampling) | 0.894 | 0.949 | 0.921 | 0.980 |
| Kumo Tabular (reference, no training of our own) | 0.922 | 0.920 | 0.921 | 0.987 |

The neural network also scored accuracy 0.941. It found 522 of 550 planets and wrongly called 62 of 968 false positives planets.

Other findings:

- Class balancing changed each model's best F1 by about 0.015 or less.
- Semi-supervised EM scored lower than the supervised model at every label level.
- k-means with k = 4 gives four planet groups with soft borders: hot super-Earths (776), warm sub-Neptunes (1,171), cooler sub-Neptunes (628) and hot giants (171).
- 657 of the 1,977 candidates get a planet probability of 0.5 or more. These probabilities are not calibrated and have no true labels to be scored against, so read them as a ranking.

## Repository layout

| Folder | Content |
|---|---|
| `kepler/` | Code, NASA data file, saved result CSVs and charts, Streamlit demo page, Google Colab notebook with a Gradio demo |
| `report/` | Final report (`Kepler_OEL_Final.docx`) and slides (`Kepler_Exoplanet_Classification_and_Grouping.pptx`) |

## How to run

### Google Colab (whole project, Gradio demo)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tahir64506/kepler-exoplanet-classification/blob/main/kepler/Kepler_OEL_Colab.ipynb)

`kepler/Kepler_OEL_Colab.ipynb` holds every script and runs the whole project in one notebook, ending in a Gradio demo with the same four tabs as the Streamlit page. Run the cells from the top: the notebook fetches the data and saved results from this repo, writes the scripts with `%%writefile` and shows the charts after each step. The Gradio cell prints a public link.

By default the three long steps (overfitting, models with cross-validation, semi-supervised EM) are skipped and the saved results are shown. Set `RUN_LONG = True` in the setup cell to run them again (30 minutes or more).

### On your own computer

Python 3.10 or newer. The scripts read and write files in the current folder, so run everything from inside `kepler`.

With [uv](https://docs.astral.sh/uv/), installed globally, no virtual environment:

    cd kepler
    uv pip install --system -r requirements.txt
    python -m streamlit run app.py

Plain pip alternative: `python -m pip install -r requirements.txt`

To rerun all experiments, use `python experiment.py` inside `kepler`. It takes 30 minutes or more and overwrites the saved result files. Each script can also be run alone, for example `python data_check.py`.

## Kumo Tabular reference run

Kumo Tabular is a pretrained NVIDIA model for a single table. It needs a GPU and Hugging Face access, so it was run once in Google Colab on a T4 GPU, on the same split. In the Colab notebook it is step 5: by default the notebook uses the saved `kumo_test_predictions.csv` (so Run all works on any runtime), and `RUN_KUMO = True` on a GPU runtime runs it again. To run the script by hand, upload `kumo_reference.py`, `kumo_plots.py`, `data_prep.py` and the CSV to Colab, then run:

    pip install structured-data-models
    python kumo_reference.py

The script saves `kumo_test_predictions.csv` and `kumo_test_results.png`. `python kumo_plots.py` redraws the chart from the CSV on any computer. Kumo's output changes slightly between runs, so the third decimal can move. The numbers in the report and slides come from the saved CSV. Weights license: OpenMDW-1.1.

## Data source

NASA Exoplanet Archive, Kepler Objects of Interest (KOI) cumulative table: https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html (column definitions). The table has 9,564 rows and 49 columns, saved here as `kepler/cumulative_2026.12.05_11.56.02.csv`.

## License

MIT, see `LICENSE`. The NASA data file remains NASA's data.
