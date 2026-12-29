# Retail Bank Telemarketing Analysis

Predicting the success of telemarketing campaigns for a retail bank using machine learning.

This project analyzes the well-known Bank Marketing dataset to predict whether a contacted client will subscribe to a term deposit. By leveraging these predictions, banks can optimize their marketing strategies, reduce costs, and improve conversion rates by prioritizing high-propensity customers.

## Overview

This repository contains an end-to-end data science pipeline that processes raw marketing data, performs exploratory data analysis (EDA), and trains a predictive model. The project emphasizes clean data engineering principles (medallion architecture) and interpretable machine learning.

**Target Variable:** `subscribed` (derived from the original `y` column - indicating if the client subscribed to a term deposit).

## Repo Structure

```
├── code/                   # Jupyter notebooks and Python scripts
│   ├── data_cleaning.ipynb # Processes Bronze data into Silver data
│   ├── eda.ipynb           # Explores Silver data and exports Gold data
│   ├── modeling.ipynb      # Trains and evaluates Logistic Regression & LightGBM models
│   └── plotting.py         # Custom visualization functions (SHAP, gains, pdp)
│
├── plots/                  # Plot export destination
│
├── pyproject.toml          # Project metadata and dependencies 
├── uv.lock                 # Lockfile for reproducible environments via uv
└── README.md               # You are here
```

## Tools

- **Language:** Python >= 3.13
- **Package Manager:** uv
- **Data Processing:** Pandas, SciPy
- **Machine Learning:** Scikit-Learn, PhiK, LightGBM
- **Model Interpretability:** SHAP
- **Visualization:** Matplotlib, Seaborn, Plotly

## Installation and Setup

#### Clone the repository
```bash
git clone https://github.com/SethGallucci/retail-bank-telemarketing.git
cd retail-bank-telemarketing
```

#### Sync the environment and install dependencies
```bash
uv sync
```

#### Activate the environment and start Jupyter
```bash
uv run jupyter lab
```

## Analysis Pipeline

To reproduce the findings, run the notebooks in the following order:

1. `data_cleaning.ipynb`
2. `eda.ipynb`
3. `modeling.ipynb`

*Ensure you have downloaded the raw `bank-additional-full.csv` [dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) and placed it in the appropriate `../data/bronze/` directory before running the first notebook.*

## Model Evaluation & Interpretability

Because this is a business-facing project, simple metrics aren't enough. The project uses tools from `plotting.py` to bridge the gap between machine learning and business value:

- **Cumulative Gains:** Allows stakeholders to see what percentage of successful subscriptions they can capture by contacting a specific top-percentile of the customer base.
- **SHAP values:** Explains *why* the model made a specific prediction, uncovering the most important drivers of customer conversion (the strongest are macroeconomic: the employment rate and the 3-month Euribor, followed by contact method and prior campaign history).