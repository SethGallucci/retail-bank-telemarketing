"""Split the data into training and test rows."""

import pandas as pd
from sklearn.model_selection import train_test_split


def split_train_test_index(df: pd.DataFrame, seed: int) -> tuple[pd.Index, pd.Index]:
    """Index labels of a stratified 80/20 split.

    eda.ipynb and modeling.ipynb both call this with the same seed, so the test rows used to
    evaluate the models are never seen by the fill values or the feature selection.
    """
    train_index: pd.Index
    test_index: pd.Index
    train_index, test_index = train_test_split(
        df.index,
        test_size=0.2,
        random_state=seed,
        stratify=df["subscribed"],
    )
    return train_index, test_index
