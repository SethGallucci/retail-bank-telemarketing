"""Build the hyperparameter searches for the logistic regression baseline and LightGBM."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SHARED_SEARCH_SETTINGS = dict(
    scoring="average_precision",
    cv=5,
    n_jobs=-1,
)


def build_logreg_search(features: pd.DataFrame, seed: int) -> GridSearchCV:
    feats_categ = features.select_dtypes(include=["category"]).columns.tolist()
    feats_num_bool = features.select_dtypes(include=["number", "bool"]).columns.tolist()

    logreg_preprocessor = ColumnTransformer(
        transformers=[
            ("num_bool", StandardScaler(), feats_num_bool),
            (
                "categ",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                ),
                feats_categ,
            ),
        ]
    )

    logreg_pipeline = Pipeline(steps=[
        ("preprocessor", logreg_preprocessor),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            ),
        ),
    ])

    return GridSearchCV(
        estimator=logreg_pipeline,
        param_grid={"model__C": np.logspace(-5, 1, 10)},
        **SHARED_SEARCH_SETTINGS,
    )


def build_lgbm_search(seed: int) -> RandomizedSearchCV:
    lgbm_base = LGBMClassifier(
        objective="binary",
        class_weight="balanced",
        n_estimators=500,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )

    lgbm_hypar_dists = dict(
        learning_rate=uniform(0.01, 0.1),
        num_leaves=randint(20, 63),
        max_depth=randint(3, 8),
        min_child_samples=randint(10, 100),
        subsample=uniform(0.6, 0.3),
        colsample_bytree=uniform(0.5, 0.4),
        reg_alpha=uniform(0, 20),
        reg_lambda=uniform(0, 20),
        feature_fraction_bynode=uniform(0.8, 0.1),
    )

    return RandomizedSearchCV(
        estimator=lgbm_base,
        param_distributions=lgbm_hypar_dists,
        n_iter=50,
        random_state=seed,
        verbose=1,
        **SHARED_SEARCH_SETTINGS,
    )
