"""Seed, file locations, and response columns shared by the notebooks and scripts."""

from pathlib import Path

NOTEBOOK_SEED = 8675309

RESPONSE_COLUMNS = ["subscribed", "call_duration_seconds"]

PROJECT_DIR = Path(__file__).resolve().parents[1]
BRONZE_PATH = PROJECT_DIR / "data/bronze/bank-additional-full.csv"
SILVER_PATH = PROJECT_DIR / "data/silver/bank-additional-full.pkl"
GOLD_PATH = PROJECT_DIR / "data/gold/bank-additional-full.pkl"
PLOTS_DIR = PROJECT_DIR / "plots"
RESULTS_DIR = PROJECT_DIR / "results"
