"""Fill missing values and select features, learning everything from the training rows only."""

import numpy as np
import pandas as pd
import phik # Monkey-patch onto pandas.
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from settings import RESPONSE_COLUMNS


def transform_missingness(dataframe: pd.DataFrame, train_index: pd.Index, columns: list|None=None) -> pd.DataFrame:

    if columns is None:
        columns = dataframe.columns

    cat_cols = (
        dataframe
        .select_dtypes(include=["object", "category"])
        .columns
        .intersection(columns)
    )
    bool_cols = (
        dataframe
        .select_dtypes(include=["bool", "boolean"])
        .columns
        .intersection(columns)
    )
    num_cols = (
        dataframe
        .select_dtypes(include=["number"])
        .columns
        .difference(bool_cols)
        .intersection(columns)
    )

    return (
        dataframe
        .assign(**{
            col: lambda d, c=col: d[c].astype("object").fillna("MISSING").astype("category")
            for col in cat_cols
        })
        .assign(**{
            f"{col}_is_missing": lambda d, c=col: d[c].isna()
            for col in [*bool_cols, *num_cols]
        })
        .assign(**{
            col: lambda d, c=col: d[c].fillna(d.loc[train_index, c].mode()[0]).astype("bool")
            for col in bool_cols
        })
        .assign(**{
            col: lambda d, c=col: d[c].fillna(d.loc[train_index, c].median()).astype("float")
            for col in num_cols
        })
        .sort_index(axis=1)
    )


def fill_random_sample(series: pd.Series, seed: int) -> pd.Series:
    null_mask = series.isna()
    num_nulls = null_mask.sum()

    if num_nulls == 0:
        return series

    samples = series.dropna().sample(n=num_nulls, replace=True, random_state=seed)
    samples.index = series[null_mask].index
    return series.fillna(samples)


def mutual_info(
    dataframe: pd.DataFrame,
    predictor_vars: list | str,
    response_vars: list | str,
    seed: int,
) -> pd.DataFrame:

    features = dataframe[predictor_vars]
    targets = dataframe[response_vars]

    mut_inf_funcs = [
        mutual_info_regression
        if (
            pd.api.types.is_float_dtype(targets[col])
            or (
                pd.api.types.is_integer_dtype(targets[col])
                and targets[col].nunique() > 10
            )
        )
        else mutual_info_classif
        for col in targets.columns
    ]

    return (
        features
        .apply(lambda col:
            fill_random_sample(col, seed)
            if pd.api.types.is_numeric_dtype(col)
            else (
                col
                .astype("object")
                .fillna("missing")
                .astype("category")
                .cat
                .codes
            )
        )
        .pipe(lambda d: pd.DataFrame(
            {
                resp_var: mi_func(d, targets[resp_var], random_state=seed)
                for resp_var, mi_func in zip(response_vars, mut_inf_funcs)
            },
            index=d.columns,
        ))
    )


def classify_mi_strength(dataframe: pd.DataFrame) -> pd.DataFrame:
    bins = [-np.inf, 0.001, 0.01, 0.05, np.inf]
    labels = [
        "noise",
        "weak",
        "modest",
        "strong",
    ]

    return (
        dataframe
        .assign(**{
            f"{col_name}_mi_strength": lambda d, c=col_name: pd.cut(
                d[c],
                bins=bins,
                labels=labels,
                right=False,
            )
            for col_name in dataframe.columns
        })
    )


def calculate_predictor_response_mi(df: pd.DataFrame, train_index: pd.Index, seed: int) -> pd.DataFrame:
    """Mutual information of each predictor with the subscription outcome and the call duration."""
    return (
        mutual_info(
            df.loc[train_index],
            df.columns.difference(df.filter(regex="^(subscribed|call_duration_seconds).*$").columns).tolist(),
            RESPONSE_COLUMNS,
            seed,
        )
        .sort_values("subscribed", ascending=False)
        .pipe(classify_mi_strength)
    )


def add_missing_flags(predictors: pd.Index, available_columns: pd.Index) -> list[str]:
    """The predictors together with those of their *_is_missing flags that are available."""
    return (
        predictors
        .union(predictors + "_is_missing")
        .intersection(available_columns)
        .tolist()
    )


def drop_low_mi_predictors(df: pd.DataFrame, predictor_response_mi: pd.DataFrame) -> pd.DataFrame:
    """Drop predictors with low mutual information, keeping the *_is_missing flags of those that remain."""
    informative_predictors = (
        predictor_response_mi
        .loc[lambda d:
            (
                (d["subscribed_mi_strength"] >= "modest") |
                (d["call_duration_seconds_mi_strength"] >= "modest")
            ) | (
                (d["subscribed_mi_strength"] >= "weak") &
                (d["call_duration_seconds_mi_strength"] >= "weak")
            )
        ]
        .index
    )

    return df[[
        *add_missing_flags(informative_predictors, predictor_response_mi.index),
        *RESPONSE_COLUMNS,
    ]]


def calculate_phi_matrix(df: pd.DataFrame, train_index: pd.Index) -> pd.DataFrame:
    """Phi-k correlation between every pair of predictors."""
    return (
        df
        .loc[train_index]
        .drop(columns=RESPONSE_COLUMNS)
        .phik_matrix(interval_cols=df.select_dtypes(include=[np.number]).columns.difference(["subscribed"]))
    )


def phi_filter(
    phik_matrix: pd.DataFrame,
    mutual_info_series: pd.Series,
    correlation_threshold: float=0.8,
    mutual_info_tolerance: float=0.005,
) -> pd.DataFrame:

    phi_m = phik_matrix.copy()
    for col in phi_m.columns:
        phi_m.loc[col, col] = 0

    while phi_m.max().max() > correlation_threshold:

        var_left, var_right = (
            phi_m
            .rename_axis("variable_left", axis=0)
            .rename_axis("variable_right", axis=1)
            .unstack()
            .idxmax()
        )

        drop_var = None

        mi_left: float = mutual_info_series.loc[var_left]
        mi_right: float = mutual_info_series.loc[var_right]

        if abs(mi_left - mi_right) < mutual_info_tolerance:
            phi_sum_left: float = phi_m[var_left].sum()
            phi_sum_right: float = phi_m[var_right].sum()
            drop_var = var_left if phi_sum_left > phi_sum_right else var_right
        else:
            drop_var = var_left if mi_left < mi_right else var_right

        phi_m = phi_m.drop(index=drop_var, columns=drop_var)

    for col in phi_m.columns:
        phi_m.loc[col, col] = 1

    return phi_m


def select_nonredundant_features(
    df: pd.DataFrame,
    phi_mat: pd.DataFrame,
    predictor_response_mi: pd.DataFrame,
) -> list[str]:
    """Names of the predictors left by the phi-k filter, with their *_is_missing flags."""
    nonredundant_predictors = phi_filter(
        phik_matrix=phi_mat,
        mutual_info_series=predictor_response_mi["subscribed"],
    ).index

    return add_missing_flags(nonredundant_predictors, df.columns)


def select_features(df: pd.DataFrame, train_index: pd.Index, seed: int) -> list[str]:
    """Apply the mutual information and phi-k filters in turn."""
    predictor_response_mi = calculate_predictor_response_mi(df, train_index, seed)
    df = drop_low_mi_predictors(df, predictor_response_mi)
    phi_mat = calculate_phi_matrix(df, train_index)
    return select_nonredundant_features(df, phi_mat, predictor_response_mi)
