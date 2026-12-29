"""Measure how much the test results vary with the train-test split.

For each split seed, the pipeline of eda.ipynb and modeling.ipynb is run from the Silver data:
fill values, feature selection, and hyperparameter searches all use that split's training rows only.
Per-split results are written to results/repeated_splits.csv and a summary is printed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from feature_selection import (
    calculate_phi_matrix,
    calculate_predictor_response_mi,
    drop_low_mi_predictors,
    select_nonredundant_features,
    transform_missingness,
)
from hyperparameter_search import build_lgbm_search, build_logreg_search

# The first seed is the one used in the notebooks, so the first row should match their results.
SPLIT_SEEDS = [8675309, 1, 2, 3, 4, 5, 6, 7, 8, 9]

PROJECT_DIR = Path(__file__).resolve().parents[1]
SILVER_PATH = PROJECT_DIR / "data/silver/bank-additional-full.pkl"
RESULTS_DIR = PROJECT_DIR / "results"


def select_features(df: pd.DataFrame, train_index: pd.Index, seed: int) -> list[str]:
    predictor_response_mi = calculate_predictor_response_mi(df, train_index, seed)
    df = drop_low_mi_predictors(df, predictor_response_mi)
    phi_mat = calculate_phi_matrix(df, train_index)
    return select_nonredundant_features(df, phi_mat, predictor_response_mi)


def cumulative_gain(y_true: pd.Series, y_probs: np.ndarray, population_percent: int) -> float:
    """Percent of all subscribers found in the top `population_percent` percent of the ranked list."""
    return (
        pd.DataFrame({"actual": y_true, "proba": y_probs})
        .sort_values("proba", ascending=False)
        .head(int(population_percent * len(y_true) / 100))
        ["actual"]
        .sum()
        / y_true.sum()
        * 100
    )


def evaluate_split(silver: pd.DataFrame, seed: int) -> dict[str, int | float | str]:
    train_index: pd.Index
    test_index: pd.Index
    train_index, test_index = train_test_split(
        silver.index,
        test_size=0.2,
        random_state=seed,
        stratify=silver["subscribed"],
    )

    df = transform_missingness(silver, train_index)
    selected_features = select_features(df, train_index, seed)

    feats_train, feats_test = df.loc[train_index, selected_features], df.loc[test_index, selected_features]
    subscribed_train, subscribed_test = df.loc[train_index, "subscribed"], df.loc[test_index, "subscribed"]

    logreg_search = build_logreg_search(feats_train, seed).fit(feats_train, subscribed_train)
    lgbm_search = build_lgbm_search(seed).fit(feats_train, subscribed_train)

    logreg_predicted_probs = logreg_search.predict_proba(feats_test)[:, 1]
    lgbm_predicted_probs = lgbm_search.predict_proba(feats_test)[:, 1]

    logreg_pr_auc = average_precision_score(subscribed_test, logreg_predicted_probs)
    lgbm_pr_auc = average_precision_score(subscribed_test, lgbm_predicted_probs)

    return {
        "split_seed": seed,
        "logreg_pr_auc": logreg_pr_auc,
        "lgbm_pr_auc": lgbm_pr_auc,
        "pr_auc_difference": lgbm_pr_auc - logreg_pr_auc,
        "percent_improvement": 100 * (lgbm_pr_auc / logreg_pr_auc - 1),
        "top_10_percent_capture": cumulative_gain(subscribed_test, lgbm_predicted_probs, 10),
        "top_20_percent_capture": cumulative_gain(subscribed_test, lgbm_predicted_probs, 20),
        "selected_features": ";".join(selected_features),
    }


def main() -> None:
    silver: pd.DataFrame = pd.read_pickle(SILVER_PATH)

    results = pd.DataFrame([evaluate_split(silver, seed) for seed in SPLIT_SEEDS])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "repeated_splits.csv", index=False)

    print(
        results
        .drop(columns=["split_seed", "selected_features"])
        .agg(["mean", "std", "min", "max"])
        .T
        .round(4)
        .to_string()
    )
    print(f"\nLightGBM wins {(results['pr_auc_difference'] > 0).sum()} of {len(results)} splits.")
    print("\nNumber of splits in which each feature was selected:")
    print(results["selected_features"].str.split(";").explode().value_counts().to_string())


if __name__ == "__main__":
    main()
