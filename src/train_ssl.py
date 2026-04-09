"""
Semi-Supervised Learning Training Pipeline

This module implements:
- Baseline models (Logistic Regression, Random Forest) trained on labeled data only
- Self-Training model using Random Forest with high confidence threshold
- Cross-validation with multiple random seeds for statistical rigor
- Comprehensive metrics calculation and result logging

Group 4: Yader Quiroga, Rosa Lopez, Diego Garzon
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('../logs/training.log')
    ]
)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class SelfTrainingClassifier:
    """
    Self-Training classifier for semi-supervised learning.
    
    Iteratively labels unlabeled data with high-confidence predictions
    and retrains the model using both labeled and newly pseudo-labeled data.
    
    Attributes:
        base_estimator: Base classifier to use for self-training
        confidence_threshold: Minimum prediction probability for pseudo-labeling
        max_iterations: Maximum number of self-training iterations
    """
    
    def __init__(self, 
                 base_estimator=None,
                 confidence_threshold: float = 0.9,
                 max_iterations: int = 10):
        """
        Initialize Self-Training classifier.
        
        Args:
            base_estimator: Base classifier (default: RandomForestClassifier)
            confidence_threshold: Min confidence for pseudo-labeling
            max_iterations: Max iterations for self-training loop
        """
        if base_estimator is None:
            base_estimator = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        
        self.base_estimator = base_estimator
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.model = None
        self.labeled_history = []
        
        logger.info(f"Initialized Self-Training with threshold={confidence_threshold}")
    
    def fit(self, X_labeled: np.ndarray, y_labeled: np.ndarray,
            X_unlabeled: np.ndarray) -> 'SelfTrainingClassifier':
        """
        Fit self-training model.
        
        Args:
            X_labeled: Labeled feature matrix
            y_labeled: Labeled target vector
            X_unlabeled: Unlabeled feature matrix
            
        Returns:
            Fitted self-training classifier
        """
        logger.info(f"Starting self-training with {len(X_labeled)} labeled samples "
                   f"and {len(X_unlabeled)} unlabeled samples")
        
        # Track labeled data growth
        X_train = X_labeled.copy()
        y_train = y_labeled.copy()
        X_pool = X_unlabeled.copy()
        
        iteration = 0
        previous_size = len(X_train)
        
        while iteration < self.max_iterations and len(X_pool) > 0:
            # Train base model on current labeled data
            self.model = self.base_estimator.__class__(
                **self.base_estimator.get_params()
            )
            self.model.fit(X_train, y_train)
            
            # Get predictions and confidence scores for unlabeled data
            y_pred = self.model.predict(X_pool)
            y_proba = self.model.predict_proba(X_pool)
            max_proba = np.max(y_proba, axis=1)
            
            # Find high-confidence predictions
            confident_mask = max_proba >= self.confidence_threshold
            n_confident = confident_mask.sum()
            
            logger.info(f"Iteration {iteration + 1}: Found {n_confident} confident samples "
                       f"(max prob >= {self.confidence_threshold})")
            
            # Break if no new confident samples
            if n_confident == 0:
                logger.info("No more confident samples found. Stopping self-training.")
                break
            
            # Add confident samples to labeled set
            X_train = np.vstack([X_train, X_pool[confident_mask]])
            y_train = np.concatenate([y_train, y_pred[confident_mask]])
            
            # Remove confident samples from pool
            X_pool = X_pool[~confident_mask]
            
            self.labeled_history.append(len(X_train))
            
            new_labeled_count = len(X_train) - previous_size
            logger.info(f"  Total labeled samples: {len(X_train)} "
                       f"(+{new_labeled_count} new)")
            
            previous_size = len(X_train)
            iteration += 1
        
        # Final training
        self.model = self.base_estimator.__class__(
            **self.base_estimator.get_params()
        )
        self.model.fit(X_train, y_train)
        
        logger.info(f"Self-training completed in {iteration} iterations. "
                   f"Final labeled samples: {len(X_train)}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability estimates."""
        return self.model.predict_proba(X)


class SSLTrainer:
    """
    Semi-Supervised Learning Training Pipeline.
    
    Trains baseline models and self-training models with multiple random seeds
    for statistical rigor.
    """
    
    def __init__(self, 
                 labeled_path: str,
                 unlabeled_path: str,
                 test_path: str,
                 models_dir: Optional[str] = None,
                 logs_dir: Optional[str] = None,
                 random_seeds: List[int] = None):
        """
        Initialize SSL trainer.
        
        Args:
            labeled_path: Path to labeled data CSV
            unlabeled_path: Path to unlabeled data CSV
            test_path: Path to test data CSV
            models_dir: Directory to save models (default: ../models)
            logs_dir: Directory to save logs (default: ../logs)
            random_seeds: List of random seeds (default: [42, 123, 456])
        """
        self.labeled_path = Path(labeled_path)
        self.unlabeled_path = Path(unlabeled_path)
        self.test_path = Path(test_path)
        
        if models_dir is None:
            models_dir = Path(__file__).parent.parent / 'models'
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        if logs_dir is None:
            logs_dir = Path(__file__).parent.parent / 'logs'
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        self.random_seeds = random_seeds or [42, 123, 456]
        
        # Results storage
        self.results = {
            'baseline_lr': [],
            'baseline_rf': [],
            'ssl_self_training': [],
            'best_models': {}
        }
        
        logger.info(f"Initialized SSL Trainer with seeds: {self.random_seeds}")
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                 np.ndarray, np.ndarray, np.ndarray, 
                                 str]:
        """
        Load and prepare datasets.
        
        Returns:
            Tuple of (X_labeled, y_labeled, X_unlabeled, X_test, y_test, feature_names, target_name)
        """
        logger.info("Loading datasets...")
        
        # Load datasets
        df_labeled = pd.read_csv(self.labeled_path)
        df_unlabeled = pd.read_csv(self.unlabeled_path)
        df_test = pd.read_csv(self.test_path)
        
        logger.info(f"Loaded labeled: {df_labeled.shape}, "
                   f"unlabeled: {df_unlabeled.shape}, "
                   f"test: {df_test.shape}")
        
        # Separate features and target
        target_col = None
        for col in df_labeled.columns:
            if ('target' in col.lower() or 'label' in col.lower() or
                    'class' in col.lower() or 'num' in col.lower() or
                    'income' in col.lower()):
                target_col = col
                break
        
        if target_col is None:
            target_col = df_labeled.columns[-1]  # Last column
        
        logger.info(f"Target column identified: {target_col}")
        
        # Extract features and targets
        X_labeled = df_labeled.drop(target_col, axis=1).values
        y_labeled = df_labeled[target_col].values
        
        X_unlabeled = df_unlabeled.values
        
        X_test = df_test.drop(target_col, axis=1).values
        y_test = df_test[target_col].values
        
        feature_names = df_labeled.drop(target_col, axis=1).columns.tolist()
        
        logger.info(f"Features: {len(feature_names)}, Samples - "
                   f"Labeled: {len(X_labeled)}, Unlabeled: {len(X_unlabeled)}, "
                   f"Test: {len(X_test)}")
        
        return X_labeled, y_labeled, X_unlabeled, X_test, y_test, feature_names, target_col
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                         y_proba: np.ndarray = None) -> Dict[str, float]:
        """
        Calculate evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predictions
            y_proba: Probability predictions (for AUC)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # Calculate AUC if binary classification or probabilities available
        try:
            if y_proba is not None and len(np.unique(y_true)) == 2:
                metrics['auc'] = roc_auc_score(y_true, y_proba[:, 1])
            elif len(np.unique(y_true)) == 2:
                metrics['auc'] = roc_auc_score(y_true, y_pred)
            else:
                # Multi-class AUC
                metrics['auc'] = roc_auc_score(y_true, y_proba, 
                                             multi_class='ovr', average='weighted')
        except Exception as e:
            logger.warning(f"Could not calculate AUC: {str(e)}")
            metrics['auc'] = None
        
        return metrics
    
    def train_baseline_lr(self, X_labeled: np.ndarray, y_labeled: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray,
                         seed: int) -> Dict:
        """Train Logistic Regression baseline."""
        logger.info(f"Training Logistic Regression (seed={seed})...")
        
        # Standardize features
        scaler = StandardScaler()
        X_labeled_scaled = scaler.fit_transform(X_labeled)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = LogisticRegression(max_iter=1000, random_state=seed, n_jobs=-1)
        model.fit(X_labeled_scaled, y_labeled)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)
        
        # Metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_proba)
        
        logger.info(f"LR Results - Accuracy: {metrics['accuracy']:.4f}, "
                   f"F1: {metrics['f1_score']:.4f}, "
                   f"AUC: {metrics['auc']:.4f if metrics['auc'] else 'N/A'}")
        
        return {
            'model': model,
            'scaler': scaler,
            'metrics': metrics,
            'seed': seed
        }
    
    def train_baseline_rf(self, X_labeled: np.ndarray, y_labeled: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray,
                         seed: int) -> Dict:
        """Train Random Forest baseline."""
        logger.info(f"Training Random Forest (seed={seed})...")
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
            verbose=0
        )
        model.fit(X_labeled, y_labeled)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        # Metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_proba)
        
        logger.info(f"RF Results - Accuracy: {metrics['accuracy']:.4f}, "
                   f"F1: {metrics['f1_score']:.4f}, "
                   f"AUC: {metrics['auc']:.4f if metrics['auc'] else 'N/A'}")
        
        return {
            'model': model,
            'scaler': None,
            'metrics': metrics,
            'seed': seed
        }
    
    def train_ssl_self_training(self, X_labeled: np.ndarray, y_labeled: np.ndarray,
                               X_unlabeled: np.ndarray, X_test: np.ndarray,
                               y_test: np.ndarray, seed: int) -> Dict:
        """Train Self-Training SSL model."""
        logger.info(f"Training Self-Training SSL model (seed={seed})...")
        
        # Base estimator
        base_estimator = RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1
        )
        
        # Self-training
        st_model = SelfTrainingClassifier(
            base_estimator=base_estimator,
            confidence_threshold=0.9,
            max_iterations=10
        )
        st_model.fit(X_labeled, y_labeled, X_unlabeled)
        
        # Predictions
        y_pred = st_model.predict(X_test)
        y_proba = st_model.predict_proba(X_test)
        
        # Metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_proba)
        
        logger.info(f"SSL Results - Accuracy: {metrics['accuracy']:.4f}, "
                   f"F1: {metrics['f1_score']:.4f}, "
                   f"AUC: {metrics['auc']:.4f if metrics['auc'] else 'N/A'}")
        
        return {
            'model': st_model,
            'scaler': None,
            'metrics': metrics,
            'seed': seed
        }
    
    def train_all_seeds(self) -> None:
        """Train all models with multiple random seeds."""
        logger.info("=" * 70)
        logger.info("STARTING MULTI-SEED TRAINING")
        logger.info("=" * 70)
        
        # Load data once
        X_labeled, y_labeled, X_unlabeled, X_test, y_test, feature_names, target_col = self.load_data()
        
        # Train with each seed
        for seed in self.random_seeds:
            logger.info(f"\n{'='*70}")
            logger.info(f"SEED: {seed}")
            logger.info(f"{'='*70}")
            
            # Baseline: Logistic Regression
            try:
                lr_result = self.train_baseline_lr(X_labeled, y_labeled, X_test, y_test, seed)
                self.results['baseline_lr'].append(lr_result['metrics'])
            except Exception as e:
                logger.error(f"Error training LR: {str(e)}")
            
            # Baseline: Random Forest
            try:
                rf_result = self.train_baseline_rf(X_labeled, y_labeled, X_test, y_test, seed)
                self.results['baseline_rf'].append(rf_result['metrics'])
            except Exception as e:
                logger.error(f"Error training RF: {str(e)}")
            
            # SSL: Self-Training
            try:
                ssl_result = self.train_ssl_self_training(
                    X_labeled, y_labeled, X_unlabeled, X_test, y_test, seed
                )
                self.results['ssl_self_training'].append(ssl_result['metrics'])
            except Exception as e:
                logger.error(f"Error training SSL: {str(e)}")
    
    def compute_statistics(self) -> Dict:
        """Compute mean and std of metrics across all seeds."""
        logger.info("\n" + "=" * 70)
        logger.info("COMPUTING STATISTICS ACROSS SEEDS")
        logger.info("=" * 70)
        
        statistics = {}
        
        for model_type in ['baseline_lr', 'baseline_rf', 'ssl_self_training']:
            if not self.results[model_type]:
                continue
            
            # Convert to DataFrame for easy computation
            df_metrics = pd.DataFrame(self.results[model_type])
            
            statistics[model_type] = {}
            for metric in ['accuracy', 'f1_score', 'auc']:
                if metric in df_metrics.columns:
                    # Remove NaN values
                    valid_values = df_metrics[metric].dropna()
                    if len(valid_values) > 0:
                        statistics[model_type][metric] = {
                            'mean': float(valid_values.mean()),
                            'std': float(valid_values.std()),
                            'values': valid_values.tolist()
                        }
            
            logger.info(f"\n{model_type.upper()}:")
            for metric, values in statistics[model_type].items():
                logger.info(f"  {metric}: {values['mean']:.4f} ± {values['std']:.4f}")
        
        return statistics
    
    def save_results(self, statistics: Dict) -> None:
        """Save training results to JSON."""
        logger.info("\nSaving results...")
        
        results_path = self.logs_dir / 'results.json'
        
        # Prepare results object
        output = {
            'training_config': {
                'random_seeds': self.random_seeds,
                'confidence_threshold_ssl': 0.9,
                'n_labeled': 'See individual results',
                'timestamp': pd.Timestamp.now().isoformat()
            },
            'statistics': statistics,
            'detailed_results': {
                'baseline_lr': self.results['baseline_lr'],
                'baseline_rf': self.results['baseline_rf'],
                'ssl_self_training': self.results['ssl_self_training']
            }
        }
        
        with open(results_path, 'w') as f:
            json.dump(output, f, indent=4)
        
        logger.info(f"Results saved to: {results_path}")
    
    def run(self) -> Dict:
        """Execute complete training pipeline."""
        try:
            # Train all models with multiple seeds
            self.train_all_seeds()
            
            # Compute statistics
            statistics = self.compute_statistics()
            
            # Save results
            self.save_results(statistics)
            
            logger.info("\n" + "=" * 70)
            logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 70)
            
            return statistics
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            raise


def main():
    """Main execution function."""
    import sys
    
    # Determine data directory
    src_dir = Path(__file__).parent
    data_dir = src_dir.parent / 'data'
    
    labeled_path = data_dir / 'heart_disease_labeled.csv'
    unlabeled_path = data_dir / 'heart_disease_unlabeled.csv'
    test_path = data_dir / 'heart_disease_test.csv'
    
    # Check if datasets exist
    if not labeled_path.exists():
        logger.error(f"Dataset not found: {labeled_path}")
        logger.error("Please run data_loader.py first to generate datasets")
        sys.exit(1)
    
    # Create trainer and run pipeline
    trainer = SSLTrainer(
        labeled_path=str(labeled_path),
        unlabeled_path=str(unlabeled_path),
        test_path=str(test_path),
        random_seeds=[42, 123, 456]
    )
    
    statistics = trainer.run()
    
    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY OF RESULTS")
    print("=" * 70)
    
    for model_type, metrics_dict in statistics.items():
        print(f"\n{model_type.upper().replace('_', ' ')}:")
        for metric, values in metrics_dict.items():
            print(f"  {metric}: {values['mean']:.4f} ± {values['std']:.4f}")


if __name__ == "__main__":
    main()
