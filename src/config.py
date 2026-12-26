"""Paths shared by the dashboard and pipeline."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("CUSTOMER_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
RAW_DATA = ROOT / "data/raw/data.csv"
CLEAN_DATA = ROOT / "data/processed/clean_data.csv"
CLUSTERED_DATA = ROOT / "data/processed/clustered_data.csv"
RUN_OUTPUT = ROOT / "outputs/runs"
MODEL_DIR = ROOT / "model"
RANDOM_STATE = 42
