"""Shared paths and season splits. Import this instead of hard-coding paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "02_Data" / "raw" / "moneypuck"
HISTORICAL_STEM = "shots_2021-2025"
TEST_STEM = "shots_2026"
TEST_SNAPSHOT_DATE = "2026-11-24"
PROCESSED_DIR = ROOT / "02_Data" / "processed"
PRED_DIR = ROOT / "03_Results" / "predictions"
METRICS_DIR = ROOT / "03_Results" / "metrics"
FIG_DIR = ROOT / "03_Results" / "figures"

# MoneyPuck labels a season by its start year (2025 = 2025-26).
TRAIN_SEASONS = [2023, 2024]
VAL_SEASONS = [2025]
TEST_SEASONS = [2026]
SPARE_SEASONS = [2021, 2022]

RANDOM_STATE = 4451
