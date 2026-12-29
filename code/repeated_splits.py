"""Measure how much the test results vary with the train-test split.

For each split seed, the pipeline of eda.ipynb and modeling.ipynb is run from the Silver data:
fill values, feature selection, and hyperparameter searches all use that split's training rows only.
Per-split results are written to results/repeated_splits.csv and a summary is printed.
"""

import pandas as pd
from sklearn.metrics import average_precision_score

from data_split import split_train_test_index
from evaluation import (
    calculate_cumulative_gains,
    calculate_percent_improvement,
    predict_subscription_probs,
    select_gains_at,
)
from feature_selection import select_features, transform_missingness
from hyperparameter_search import build_lgbm_search, build_logreg_search
from settings import NOTEBOOK_SEED, RESULTS_DIR, SILVER_PATH

# The notebooks' seed comes first, so the first row should match their results.
SPLIT_SEEDS = [NOTEBOOK_SEED, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def calculate_top_percent_captures(subscribed, predicted_probs) -> tuple[float, float]:
    """Percentage of all subscribers found in the top 10 and the top 20 percent of the ranked customers."""
    top_10_percent_capture, top_20_percent_capture = (
        calculate_cumulative_gains(subscribed, predicted_probs)
        .pipe(select_gains_at, [10, 20])
        ["cumulative_gain"]
        .mul(100)
    )
    return top_10_percent_capture, top_20_percent_capture


def evaluate_split(silver: pd.DataFrame, seed: int) -> dict[str, int | float | str]:
    train_index, test_index = split_train_test_index(silver, seed)

    df = transform_missingness(silver, train_index)
    selected_features = select_features(df, train_index, seed)

    feats_train, feats_test = df.loc[train_index, selected_features], df.loc[test_index, selected_features]
    subscribed_train, subscribed_test = df.loc[train_index, "subscribed"], df.loc[test_index, "subscribed"]

    logreg_search = build_logreg_search(feats_train, seed).fit(feats_train, subscribed_train)
    lgbm_search = build_lgbm_search(seed).fit(feats_train, subscribed_train)

    logreg_predicted_probs = predict_subscription_probs(logreg_search, feats_test)
    lgbm_predicted_probs = predict_subscription_probs(lgbm_search, feats_test)

    logreg_pr_auc = average_precision_score(subscribed_test, logreg_predicted_probs)
    lgbm_pr_auc = average_precision_score(subscribed_test, lgbm_predicted_probs)

    logreg_top_10_percent_capture, logreg_top_20_percent_capture = calculate_top_percent_captures(
        subscribed_test, logreg_predicted_probs
    )
    lgbm_top_10_percent_capture, lgbm_top_20_percent_capture = calculate_top_percent_captures(
        subscribed_test, lgbm_predicted_probs
    )

    return {
        "split_seed": seed,
        "logreg_pr_auc": logreg_pr_auc,
        "lgbm_pr_auc": lgbm_pr_auc,
        "pr_auc_difference": lgbm_pr_auc - logreg_pr_auc,
        "percent_improvement": calculate_percent_improvement(lgbm_pr_auc, logreg_pr_auc),
        "logreg_top_10_percent_capture": logreg_top_10_percent_capture,
        "lgbm_top_10_percent_capture": lgbm_top_10_percent_capture,
        "logreg_top_20_percent_capture": logreg_top_20_percent_capture,
        "lgbm_top_20_percent_capture": lgbm_top_20_percent_capture,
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
