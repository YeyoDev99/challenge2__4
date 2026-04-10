"""
Data Loader and Preprocessing Module for Semi-Supervised Learning Challenge
Dataset: Electric Vehicle Population Data

This module handles:
- Loading local CSV dataset
- Cleaning and preprocessing data
- Encoding categorical variables
- Splitting into labeled, unlabeled, and test sets
- Saving processed datasets to CSV files

Group 4: Yader Quiroga, Rosa Lopez, Diego Garzon
"""

import logging
from pathlib import Path
from typing import Tuple, Optional
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# -------------------------------
# Configure logging
# -------------------------------
log_dir = Path(__file__).parent.parent / "logs"
log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_dir / "data_loading.log")
    ]
)

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class DataLoader:
    """
    Handles loading and preprocessing of Electric Vehicle dataset.
    """

    def __init__(
        self,
        filename: str = "Electric_Vehicle_Population_Data.csv",
        target_col: str = "Electric Vehicle Type",
        data_dir: Optional[str] = None,
        random_state: int = 42
    ):
        self.filename = filename
        self.target_col = target_col
        self.random_state = random_state

        if data_dir is None:
            data_dir = Path(__file__).parent.parent / "data"

        self.data_dir = Path(data_dir)
        self.file_path = self.data_dir / self.filename

        if not self.file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.file_path}")

        logger.info(f"Initialized DataLoader with file: {self.file_path}")

    # ----------------------------------
    # Load dataset
    # ----------------------------------
    def load_dataset(self) -> pd.DataFrame:
        logger.info("Loading CSV dataset...")

        try:
            df = pd.read_csv(self.file_path)
            logger.info(f"Dataset loaded successfully. Shape: {df.shape}")
            return df

        except Exception as e:
            logger.error(f"Error loading CSV: {str(e)}")
            raise

    # ----------------------------------
    # Clean dataset
    # ----------------------------------
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning dataset...")

        df_clean = df.copy()

        # Drop irrelevant columns
        drop_cols = [
            "VIN (1-10)",
            "DOL Vehicle ID",
            "Vehicle Location",
            "Electric Range",
            "Model",
            "Make"
        ]

        existing_drop_cols = [col for col in drop_cols if col in df_clean.columns]
        df_clean.drop(columns=existing_drop_cols, inplace=True)

        logger.info(f"Dropped columns: {existing_drop_cols}")

        # Remove rows where target is missing
        df_clean = df_clean.dropna(subset=[self.target_col])

        # Fill numeric missing values with median
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_clean[col].isnull().any():
                df_clean[col].fillna(df_clean[col].median(), inplace=True)

        # Fill categorical missing values with mode
        categorical_cols = df_clean.select_dtypes(include=["object"]).columns
        for col in categorical_cols:
            if df_clean[col].isnull().any():
                df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)

        # Drop remaining nulls if any
        df_clean.dropna(inplace=True)

        logger.info(f"Cleaned dataset shape: {df_clean.shape}")
        return df_clean

    # ----------------------------------
    # Encode categorical variables
    # ----------------------------------
    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Encoding categorical variables...")

        df_encoded = df.copy()

        # Encode target column
        if df_encoded[self.target_col].dtype == "object":
            target_encoder = LabelEncoder()
            df_encoded[self.target_col] = target_encoder.fit_transform(
                df_encoded[self.target_col]
            )

            logger.info(
                f"Encoded target classes: {list(target_encoder.classes_)}"
            )

        # Identify categorical columns excluding target
        categorical_cols = df_encoded.select_dtypes(include=["object"]).columns
        categorical_cols = [
            col for col in categorical_cols if col != self.target_col
        ]

        # One-hot encode categorical features
        df_encoded = pd.get_dummies(
            df_encoded,
            columns=categorical_cols,
            drop_first=True
        )

        logger.info(f"Encoded dataset shape: {df_encoded.shape}")
        return df_encoded

    # ----------------------------------
    # Split dataset
    # ----------------------------------
    def split_data(
        self,
        df: pd.DataFrame,
        labeled_ratio: float = 0.10,
        unlabeled_ratio: float = 0.70,
        test_ratio: float = 0.20
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

        logger.info(
            f"Splitting dataset: "
            f"{labeled_ratio*100:.0f}% labeled, "
            f"{unlabeled_ratio*100:.0f}% unlabeled, "
            f"{test_ratio*100:.0f}% test"
        )

        total = labeled_ratio + unlabeled_ratio + test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError("Ratios must sum to 1.0")

        # Separate test set
        df_temp, test_df = train_test_split(
            df,
            test_size=test_ratio,
            random_state=self.random_state,
            stratify=df[self.target_col]
        )

        # Split remaining into labeled and unlabeled
        labeled_size = labeled_ratio / (1 - test_ratio)

        labeled_df, unlabeled_df = train_test_split(
            df_temp,
            train_size=labeled_size,
            random_state=self.random_state,
            stratify=df_temp[self.target_col]
        )

        # Remove target column from unlabeled set
        unlabeled_df = unlabeled_df.drop(columns=[self.target_col])

        logger.info("Split complete:")
        logger.info(f"Labeled: {labeled_df.shape}")
        logger.info(f"Unlabeled: {unlabeled_df.shape}")
        logger.info(f"Test: {test_df.shape}")

        return labeled_df, unlabeled_df, test_df

    # ----------------------------------
    # Save processed datasets
    # ----------------------------------
    def save_datasets(
        self,
        labeled_df: pd.DataFrame,
        unlabeled_df: pd.DataFrame,
        test_df: pd.DataFrame
    ):
        logger.info("Saving processed datasets...")

        labeled_df.to_csv(self.data_dir / "ev_labeled.csv", index=False)
        unlabeled_df.to_csv(self.data_dir / "ev_unlabeled.csv", index=False)
        test_df.to_csv(self.data_dir / "ev_test.csv", index=False)

        logger.info("Datasets saved successfully.")

    # ----------------------------------
    # Full pipeline
    # ----------------------------------
    def load_and_process(self):
        logger.info("=" * 70)
        logger.info("Starting preprocessing pipeline")
        logger.info("=" * 70)

        df = self.load_dataset()
        df = self.clean_data(df)
        df = self.encode_categorical(df)

        labeled_df, unlabeled_df, test_df = self.split_data(df)

        self.save_datasets(labeled_df, unlabeled_df, test_df)

        logger.info("=" * 70)
        logger.info("Pipeline completed successfully!")
        logger.info("=" * 70)

        return labeled_df, unlabeled_df, test_df


# ----------------------------------
# Main execution
# ----------------------------------
def main():
    try:
        loader = DataLoader()

        labeled, unlabeled, test = loader.load_and_process()

        print("\n" + "=" * 70)
        print("DATASET SUMMARY")
        print("=" * 70)
        print(f"Labeled Set Shape: {labeled.shape}")
        print(f"Unlabeled Set Shape: {unlabeled.shape}")
        print(f"Test Set Shape: {test.shape}")

        print("\nSample labeled data:")
        print(labeled.head())

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()