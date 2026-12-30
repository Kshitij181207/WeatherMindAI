"""Data loading utilities for WeatherMind AI (pure Python, no Streamlit imports)."""

from pathlib import Path

import pandas as pd

from src.config import REQUIRED_WEATHER_COLUMNS, SAMPLE_DATA_PATH


def load_sample_weather(csv_path: Path = SAMPLE_DATA_PATH) -> pd.DataFrame:
    """Load and validate the synthetic sample weather dataset from disk.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If any expected column is missing.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Sample dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    missing_columns = [col for col in REQUIRED_WEATHER_COLUMNS if col not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Sample dataset is missing required columns: {missing}")

    return df


def celsius_to_fahrenheit(temp_c: float) -> float:
    """Convert a temperature value from Celsius to Fahrenheit."""
    return (temp_c * 9.0 / 5.0) + 32.0
