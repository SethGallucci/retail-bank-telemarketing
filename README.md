# Retail Bank Telemarketing

This project predicts whether a bank client will subscribe to a term deposit when called in a telemarketing campaign. The bank can use the predictions to decide which clients to call first.

## Data

The data is the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`): 41,188 calls made by a Portuguese bank between May 2008 and November 2010. Each row has the client's details, the history of earlier contacts, five economic indicators for the period, and whether the client subscribed. About 11 percent of the calls ended in a subscription.

The length of the call is in the data, but it is not used as a feature. It is known only after the call ends, and by then the outcome is known too.

## Method

The work is in three notebooks, which run in this order.

1. `data_cleaning.ipynb` renames the columns, sets their types, and marks the dataset's "unknown" values as missing.
2. `eda.ipynb` plots the data and selects the features. It keeps the predictors that share enough mutual information with the outcome, then removes redundant ones: where two predictors have a phi-k correlation above 0.8, it drops the one with less mutual information.
3. `modeling.ipynb` fits a logistic regression as the baseline and a LightGBM gradient-boosted model, each tuned by 5-fold cross-validation, and evaluates both on the test set.

The split is 80 percent training and 20 percent test, stratified on the outcome. The fill values for missing data, the feature selection, and all model fitting use the training rows only.

The metric is the area under the precision-recall curve (PR-AUC). With 11 percent positives, accuracy and ROC AUC are dominated by the clients who do not subscribe. PR-AUC measures how well the model ranks the clients who do.

## Results

With the notebooks' seed, on the 8,238 test rows:

| Model | Test PR-AUC |
|---|---|
| Logistic regression | 0.394 |
| LightGBM | 0.449 |

A model that ranks clients at random would score about 0.11.

One split is one sample, so `repeated_splits.py` repeats the whole procedure, feature selection included, over 10 random splits. The per-split numbers are in `results/repeated_splits.csv`.

| Over 10 splits | Mean | Lowest | Highest |
|---|---|---|---|
| Logistic regression test PR-AUC | 0.396 | 0.347 | 0.451 |
| LightGBM test PR-AUC | 0.464 | 0.440 | 0.485 |
| Subscribers in the top 10 percent of the logistic regression ranking | 39.0% | 34.2% | 43.9% |
| Subscribers in the top 10 percent of the LightGBM ranking | 45.0% | 42.7% | 46.8% |
| Subscribers in the top 20 percent of the logistic regression ranking | 55.4% | 46.9% | 62.3% |
| Subscribers in the top 20 percent of the LightGBM ranking | 63.9% | 61.0% | 66.7% |

LightGBM scored above the baseline in all 10 splits, on PR-AUC and on both of these shares. Calling the 20 percent of clients LightGBM ranks highest reaches about 64 percent of the clients who would subscribe, against about 55 percent with the baseline's ranking. Calling 20 percent of clients at random would reach 20 percent.

![Cumulative gains of both models on the test set, in the notebooks' run](plots/cumulative_gains_lgbm.png)

In the notebooks' run, the features LightGBM used most were the 3-month Euribor rate, the client's age, the number of contacts in this campaign, and the job type. The SHAP summary shows how each feature moves the predictions. `modeling.ipynb` also has the partial dependence plots and the lift charts, and all the figures are in `plots/`.

![SHAP summary of the LightGBM model](plots/shap_lgbm.png)

## Limits

- The selected features change from split to split. Age, contact medium, days since the previous campaign's contact, number of contacts in this campaign, and the previous campaign's outcome were selected in all 10 splits. The Euribor rate was selected in 7 and the employment rate in 2. The baseline's score varies more than LightGBM's, and its lowest scores came in splits where the Euribor rate was not selected. The feature importances above describe one run.
- The 10 splits draw on the same 41,188 rows. Their spread shows how much the result depends on the split. It is not a confidence interval.
- The calls span May 2008 to November 2010, when the 3-month Euribor rate fell from about 5 percent to under 1 percent, and the economic indicators carry much of the signal. A model trained on this data would need retraining before use in another period.
- The partial dependence plots are reliable only where the data is dense. In sparse regions they show what the model extrapolates, which the bank would have to test before acting on it.

## Running it

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13 or later.

```bash
git clone https://github.com/SethGallucci/retail-bank-telemarketing.git
cd retail-bank-telemarketing
uv sync
```

Download `bank-additional-full.csv` from the dataset page and put it in `data/bronze/`. Then start Jupyter and run the three notebooks in order:

```bash
uv run jupyter lab
```

To repeat the 10-split measurement, which takes a few minutes:

```bash
cd code
uv run python repeated_splits.py
```

## Files

- `code/data_cleaning.ipynb`, `code/eda.ipynb`, `code/modeling.ipynb`: the three notebooks.
- `code/repeated_splits.py`: the 10-split measurement.
- `code/settings.py`: the seed, the file locations, and the names of the response columns.
- `code/data_split.py`: the stratified split that the notebooks and the script share.
- `code/feature_selection.py`: the fill, mutual information, and phi-k functions.
- `code/hyperparameter_search.py`: the two cross-validated searches.
- `code/evaluation.py`: the precision-recall, lift, and gains calculations.
- `code/plotting.py`: the plotting functions.
- `plots/`: the figures the notebooks save.
- `results/repeated_splits.csv`: the results of each split.
