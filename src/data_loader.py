"""
Data Loader and Preprocessing Module for Semi-Supervised Learning Challenge

This module handles:
- Downloading datasets from UCI ML Repository
- Cleaning and preprocessing data
- Splitting into labeled, unlabeled, and test sets
- Saving processed datasets to CSV files

Group 4: Yader Quiroga, Rosa Lopez, Diego Garzon
"""

import os
import logging
from pathlib import Path
from typing import Tuple, Optional
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('../logs/data_loading.log')
    ]
)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class DataLoader:
    """
    Handles downloading and preprocessing of classification datasets.
    
    Attributes:
        dataset_name (str): Name of the dataset to load
        data_dir (Path): Directory to save processed data
        random_state (int): Random seed for reproducibility
    """
    
    def __init__(self, 
                 dataset_name: str = "heart_disease",
                 data_dir: Optional[str] = None,
                 random_state: int = 42):
        """
        Initialize DataLoader.
        
        Args:
            dataset_name: 'heart_disease' or 'adult'
            data_dir: Path to data directory (defaults to ../data)
            random_state: Random seed for reproducibility
        """
        self.dataset_name = dataset_name.lower()
        self.random_state = random_state
        
        # Set data directory
        if data_dir is None:
            data_dir = Path(__file__).parent.parent / 'data'
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Dataset configurations
        self.dataset_configs = {
            'heart_disease': {
                'id': 45,
                'target': 'num',
                'description': 'Heart Disease Dataset'
            },
            'adult': {
                'id': 2,
                'target': 'income',
                'description': 'Adult Dataset'
            }
        }
        
        if self.dataset_name not in self.dataset_configs:
            raise ValueError(f"Dataset '{dataset_name}' not supported. "
                           f"Choose from: {list(self.dataset_configs.keys())}")
        
        self.config = self.dataset_configs[self.dataset_name]
        logger.info(f"Initialized DataLoader for: {self.config['description']}")
    
    def download_dataset(self) -> Tuple[pd.DataFrame, str]:
        """
        Download dataset from UCI ML Repository.
        
        Returns:
            Tuple of (DataFrame, target_column_name)
        """
        logger.info(f"Downloading {self.config['description']} (ID: {self.config['id']})...")
        
        try:
            dataset = fetch_ucirepo(id=self.config['id'])
            X = dataset.data.features
            y = dataset.data.targets
            
            # Combine features and targets
            df = pd.concat([X, y], axis=1)
            
            logger.info(f"Dataset downloaded successfully. Shape: {df.shape}")
            return df, self.config['target']
            
        except Exception as e:
            logger.error(f"Error downloading dataset: {str(e)}")
            raise
    
    def clean_data(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        Clean dataset: handle missing values and basic preprocessing.
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning dataset...")
        df_clean = df.copy()
        
        # Log initial missing values
        missing_info = df_clean.isnull().sum()
        if missing_info.sum() > 0:
            logger.info(f"Missing values found:\n{missing_info[missing_info > 0]}")
        
        # Handle missing values
        # For numeric columns: fill with median
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_clean[col].isnull().any():
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                logger.info(f"Filled {col} missing values with median: {median_val}")
        
        # For categorical columns: fill with mode or remove
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_clean[col].isnull().any():
                mode_val = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown'
                df_clean[col].fillna(mode_val, inplace=True)
                logger.info(f"Filled {col} missing values with mode: {mode_val}")
        
        # Remove any remaining rows with missing values
        initial_rows = len(df_clean)
        df_clean = df_clean.dropna()
        removed_rows = initial_rows - len(df_clean)
        if removed_rows > 0:
            logger.info(f"Removed {removed_rows} rows with missing values")
        
        logger.info(f"Data cleaning complete. Final shape: {df_clean.shape}")
        return df_clean
    
    def encode_categorical(self, df: pd.DataFrame, target_col: str, 
                          fit_encoder: bool = True) -> pd.DataFrame:
        """
        Encode categorical variables.
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            fit_encoder: Whether to fit new encoder or use existing
            
        Returns:
            DataFrame with encoded categorical variables
        """
        logger.info("Encoding categorical variables...")
        df_encoded = df.copy()
        
        # Identify categorical columns (excluding target)
        categorical_cols = df_encoded.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != target_col]
        
        # Encode target variable with LabelEncoder
        if df_encoded[target_col].dtype == 'object':
            le = LabelEncoder()
            df_encoded[target_col] = le.fit_transform(df_encoded[target_col])
            logger.info(f"Encoded target '{target_col}' with classes: {le.classes_}")
        
        # Encode categorical features with one-hot encoding
        for col in categorical_cols:
            # Get unique values count
            n_unique = df_encoded[col].nunique()
            
            if n_unique <= 2:
                # Binary encode
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col])
                logger.info(f"Binary encoded '{col}' with values: {le.classes_}")
            else:
                # One-hot encode
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                df_encoded = df_encoded.drop(col, axis=1)
                logger.info(f"One-hot encoded '{col}' ({n_unique} categories)")
        
        logger.info(f"Encoding complete. Final shape: {df_encoded.shape}")
        return df_encoded
    
    def split_data(self, df: pd.DataFrame, target_col: str,
                   labeled_ratio: float = 0.10,
                   unlabeled_ratio: float = 0.70,
                   test_ratio: float = 0.20) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into labeled, unlabeled (without labels), and test sets.
        
        Args:
            df: Preprocessed DataFrame
            target_col: Name of target column
            labeled_ratio: Proportion for labeled set
            unlabeled_ratio: Proportion for unlabeled set
            test_ratio: Proportion for test set
            
        Returns:
            Tuple of (labeled_df, unlabeled_df, test_df)
        """
        logger.info(f"Splitting data: {labeled_ratio*100:.0f}% labeled, "
                   f"{unlabeled_ratio*100:.0f}% unlabeled, {test_ratio*100:.0f}% test")
        
        # Verify proportions
        total = labeled_ratio + unlabeled_ratio + test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(f"Proportions must sum to 1.0, got {total}")
        
        # First split: separate test set (20%)
        df_temp, test_df = train_test_split(
            df,
            test_size=test_ratio,
            random_state=self.random_state,
            stratify=df[target_col] if target_col in df.columns else None
        )
        
        # Second split: separate labeled and unlabeled
        # Adjust ratio for remaining data
        labeled_size = labeled_ratio / (1 - test_ratio)
        labeled_df, unlabeled_df = train_test_split(
            df_temp,
            train_size=labeled_size,
            random_state=self.random_state,
            stratify=df_temp[target_col] if target_col in df_temp.columns else None
        )
        
        # For unlabeled set, remove target column
        unlabeled_df_no_target = unlabeled_df.copy()
        
        logger.info(f"Data split complete:")
        logger.info(f"  Labeled:   {len(labeled_df)} samples ({len(labeled_df)/len(df)*100:.1f}%)")
        logger.info(f"  Unlabeled: {len(unlabeled_df)} samples ({len(unlabeled_df)/len(df)*100:.1f}%)")
        logger.info(f"  Test:      {len(test_df)} samples ({len(test_df)/len(df)*100:.1f}%)")
        
        return labeled_df, unlabeled_df_no_target, test_df
    
    def save_datasets(self, labeled_df: pd.DataFrame, 
                     unlabeled_df: pd.DataFrame,
                     test_df: pd.DataFrame) -> None:
        """
        Save processed datasets to CSV files.
        
        Args:
            labeled_df: Labeled dataset with features and target
            unlabeled_df: Unlabeled dataset (features only)
            test_df: Test dataset with features and target
        """
        logger.info("Saving datasets to CSV files...")
        
        try:
            labeled_path = self.data_dir / f'{self.dataset_name}_labeled.csv'
            unlabeled_path = self.data_dir / f'{self.dataset_name}_unlabeled.csv'
            test_path = self.data_dir / f'{self.dataset_name}_test.csv'
            
            labeled_df.to_csv(labeled_path, index=False)
            unlabeled_df.to_csv(unlabeled_path, index=False)
            test_df.to_csv(test_path, index=False)
            
            logger.info(f"Labeled data saved to: {labeled_path}")
            logger.info(f"Unlabeled data saved to: {unlabeled_path}")
            logger.info(f"Test data saved to: {test_path}")
            
        except Exception as e:
            logger.error(f"Error saving datasets: {str(e)}")
            raise
    
    def load_and_process(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Complete pipeline: download, clean, encode, and split data.
        
        Returns:
            Tuple of (labeled_df, unlabeled_df, test_df)
        """
        logger.info("=" * 70)
        logger.info(f"Starting data loading and preprocessing pipeline")
        logger.info("=" * 70)
        
        # Download dataset
        df, target_col = self.download_dataset()
        
        # Clean data
        df_clean = self.clean_data(df, target_col)
        
        # Encode categorical variables
        df_encoded = self.encode_categorical(df_clean, target_col)
        
        # Split data
        labeled_df, unlabeled_df, test_df = self.split_data(df_encoded, target_col)
        
        # Save datasets
        self.save_datasets(labeled_df, unlabeled_df, test_df)
        
        logger.info("=" * 70)
        logger.info("Data loading and preprocessing pipeline completed successfully!")
        logger.info("=" * 70)
        
        return labeled_df, unlabeled_df, test_df


def main():
    """
    Main function to execute data loading pipeline.
    """
    try:
        # Create data loader for Heart Disease dataset
        loader = DataLoader(dataset_name='heart_disease', random_state=42)
        
        # Execute pipeline
        labeled, unlabeled, test = loader.load_and_process()
        
        # Print summary statistics
        print("\n" + "=" * 70)
        print("DATASET SUMMARY")
        print("=" * 70)
        print(f"\nLabeled Set Shape: {labeled.shape}")
        print(f"Unlabeled Set Shape: {unlabeled.shape}")
        print(f"Test Set Shape: {test.shape}")
        print(f"\nLabeled Set Sample:\n{labeled.head()}")
        print(f"\nUnlabeled Set Sample:\n{unlabeled.head()}")
        print(f"\nTest Set Sample:\n{test.head()}")
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
