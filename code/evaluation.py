"""Measure how well predicted probabilities rank the customers who subscribe."""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def predict_subscription_probs(model, features: pd.DataFrame) -> np.ndarray:
    """Predicted probability that each customer subscribes."""
    return model.predict_proba(features)[:, 1]


def calculate_precision_recall(y_true, y_probs) -> pd.DataFrame:
    """Precision and recall at each probability threshold."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)

    return pd.DataFrame({
        "Precision": precisions,
        "Recall": recalls,
        "Threshold": list(thresholds) + [1.0],
    })


def calculate_percent_improvement(score: float, baseline_score: float) -> float:
    return 100 * (score / baseline_score - 1)


def rank_by_probability(y_true, y_probs) -> pd.DataFrame:
    """Actual outcomes ordered from the most to the least likely to subscribe."""
    return (
        pd.DataFrame({"actual": y_true, "proba": y_probs})
        .sort_values("proba", ascending=False)
        .reset_index(drop=True)
        .assign(population_percent=lambda d: 100 * (np.arange(1, len(d) + 1) / len(d)))
    )


def calculate_decile_lift(y_true, y_probs) -> pd.DataFrame:
    """Conversion rate of each tenth of the ranked list, and its ratio to the overall rate."""
    return (
        rank_by_probability(y_true, y_probs)
        .assign(decile=lambda d: d.index // (len(d) // 10) + 1)
        .assign(decile=lambda d: d["decile"].clip(upper=10))
        .groupby("decile")
        ["actual"]
        .mean()
        .reset_index()
        .rename(columns={"actual": "conversion_rate"})
        .assign(lift=lambda d: d["conversion_rate"] / y_true.mean())
    )


def calculate_cumulative_lift(y_true, y_probs) -> pd.DataFrame:
    """Conversion rate from the top of the ranked list down to each customer, and its ratio to the overall rate."""
    return (
        rank_by_probability(y_true, y_probs)
        .assign(
            cumulative_conversion_rate=lambda d: d["actual"].cumsum() / np.arange(1, len(d) + 1),
            cumulative_lift=lambda d: d["cumulative_conversion_rate"] / d["actual"].mean(),
        )
    )


def calculate_cumulative_gains(y_true, y_probs) -> pd.DataFrame:
    """Share of all subscribers found from the top of the ranked list down to each customer."""
    return (
        rank_by_probability(y_true, y_probs)
        .assign(
            cumulative_positives=lambda d: d["actual"].cumsum(),
            cumulative_gain=lambda d: d["cumulative_positives"] / d["actual"].sum(),
        )
    )


def select_gains_at(gains: pd.DataFrame, population_percents: Iterable[int]) -> pd.DataFrame:
    """Rows of the cumulative gains where the given percentages of customers have been contacted."""
    row_positions = [int(p * len(gains) / 100) - 1 for p in population_percents]
    return gains.iloc[[i for i in row_positions if i >= 0]]
