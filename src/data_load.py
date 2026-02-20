# src/data_loader.py

import os
import pandas as pd


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load dataset from a CSV file.

    Parameters:
    ----------
    file_path : str
        Path to the CSV file.

    Returns:
    -------
    pd.DataFrame
        Loaded dataset.
    """

    # Check if file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at path: {file_path}")

    try:
        df = pd.read_csv(file_path)
        print("Data loaded successfully.")
        print(f"Shape of dataset: {df.shape}")
        return df

    except Exception as e:
        raise Exception(f"Error while loading data: {e}")