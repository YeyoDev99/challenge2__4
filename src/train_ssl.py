"""
Semi-Supervised Learning Training Pipeline
Dataset: Electric Vehicle Population Data

This module implements:
- Baseline models (Logistic Regression, Random Forest)
- Self-Training SSL model
- Multi-seed evaluation
- Metrics and result logging

Group 4: Yader Quiroga, Rosa Lopez, Diego Garzon
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")

# -------------------------------------------------
# Logging
# -------------------------------------------------
log_dir = Path(__file__).parent.parent / "logs"
log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_dir / "training.log")
    ]
)

logger = logging.getLogger(__name__)


# -------------------------------------------------
# Self Training Classifier
# -------------------------------------------------
class SelfTrainingClassifier:
    def __init__(
        self,
        base_estimator=None,
        confidence_threshold=0.8,
        max_iterations=10
    ):
        if base_estimator is None:
            base_estimator = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced"
            )

        self.base_estimator = base_estimator
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.model = None

    def fit(self, X_labeled, y_labeled, X_unlabeled):
        X_train = X_labeled.copy()
        y_train = y_labeled.copy()
        X_pool = X_unlabeled.copy()

        for iteration in range(self.max_iterations):
            self.model = self.base_estimator.__class__(
                **self.base_estimator.get_params()
            )

            self.model.fit(X_train, y_train)

            if len(X_pool) == 0:
                break

            y_pred = self.model.predict(X_pool)
            y_proba = self.model.predict_proba(X_pool)
            max_probs = np.max(y_proba, axis=1)

            confident_mask = max_probs >= self.confidence_threshold
            n_confident = confident_mask.sum()

            logger.info(
                f"Iteration {iteration+1}: {n_confident} confident pseudo-labels"
            )

            if n_confident == 0:
                break

            X_train = np.vstack([X_train, X_pool[confident_mask]])
            y_train = np.concatenate([y_train, y_pred[confident_mask]])
            X_pool = X_pool[~confident_mask]

        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# -------------------------------------------------
# SSL Trainer
# -------------------------------------------------
class SSLTrainer:
    def __init__(
        self,
        labeled_path: str,
        unlabeled_path: str,
        test_path: str,
        random_seeds: List[int] = None
    ):
        self.labeled_path = Path(labeled_path)
        self.unlabeled_path = Path(unlabeled_path)
        self.test_path = Path(test_path)

        self.random_seeds = random_seeds or [42, 123, 456]

        self.target_col = "Electric Vehicle Type"

        self.results = {
            "baseline_lr": [],
            "baseline_rf": [],
            "ssl_self_training": []
        }

    # -------------------------------------------------
    # Load Data
    # -------------------------------------------------
    def load_data(self):
        logger.info("Loading datasets...")

        df_labeled = pd.read_csv(self.labeled_path)
        df_unlabeled = pd.read_csv(self.unlabeled_path)
        df_test = pd.read_csv(self.test_path)

        X_labeled = df_labeled.drop(self.target_col, axis=1).values
        y_labeled = df_labeled[self.target_col].values

        X_unlabeled = df_unlabeled.values

        X_test = df_test.drop(self.target_col, axis=1).values
        y_test = df_test[self.target_col].values

        return X_labeled, y_labeled, X_unlabeled, X_test, y_test

    # -------------------------------------------------
    # Metrics
    # -------------------------------------------------
    def calculate_metrics(self, y_true, y_pred, y_proba=None):
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1_score": f1_score(y_true, y_pred, average="weighted")
        }

        try:
            metrics["auc"] = roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="weighted"
            )
        except:
            metrics["auc"] = None

        return metrics

    # -------------------------------------------------
    # Logistic Regression
    # -------------------------------------------------
    def train_baseline_lr(self, X_labeled, y_labeled, X_test, y_test, seed):
        logger.info(f"Training Logistic Regression seed={seed}")

        scaler = StandardScaler()
        X_labeled_scaled = scaler.fit_transform(X_labeled)
        X_test_scaled = scaler.transform(X_test)

        model = LogisticRegression(
            max_iter=1000,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1
        )

        model.fit(X_labeled_scaled, y_labeled)

        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)

        metrics = self.calculate_metrics(y_test, y_pred, y_proba)

        auc_text = f"{metrics['auc']:.4f}" if metrics["auc"] is not None else "N/A"
        logger.info(
            f"LR Accuracy={metrics['accuracy']:.4f}, "
            f"F1={metrics['f1_score']:.4f}, AUC={auc_text}"
        )

        return metrics

    # -------------------------------------------------
    # Random Forest
    # -------------------------------------------------
    def train_baseline_rf(self, X_labeled, y_labeled, X_test, y_test, seed):
        logger.info(f"Training Random Forest seed={seed}")

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced"
        )

        model.fit(X_labeled, y_labeled)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

        metrics = self.calculate_metrics(y_test, y_pred, y_proba)

        auc_text = f"{metrics['auc']:.4f}" if metrics["auc"] is not None else "N/A"
        logger.info(
            f"RF Accuracy={metrics['accuracy']:.4f}, "
            f"F1={metrics['f1_score']:.4f}, AUC={auc_text}"
        )

        return metrics

    # -------------------------------------------------
    # SSL Self Training
    # -------------------------------------------------
    def train_ssl(self, X_labeled, y_labeled, X_unlabeled, X_test, y_test, seed):
        logger.info(f"Training Self-Training SSL seed={seed}")

        base_rf = RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced"
        )

        ssl_model = SelfTrainingClassifier(
            base_estimator=base_rf,
            confidence_threshold=0.8,
            max_iterations=10
        )

        ssl_model.fit(X_labeled, y_labeled, X_unlabeled)

        y_pred = ssl_model.predict(X_test)
        y_proba = ssl_model.predict_proba(X_test)

        metrics = self.calculate_metrics(y_test, y_pred, y_proba)

        auc_text = f"{metrics['auc']:.4f}" if metrics["auc"] is not None else "N/A"
        logger.info(
            f"SSL Accuracy={metrics['accuracy']:.4f}, "
            f"F1={metrics['f1_score']:.4f}, AUC={auc_text}"
        )

        return metrics

    # -------------------------------------------------
    # Run Training
    # -------------------------------------------------
    def run(self):
        X_labeled, y_labeled, X_unlabeled, X_test, y_test = self.load_data()

        for seed in self.random_seeds:
            logger.info("=" * 60)
            logger.info(f"SEED {seed}")
            logger.info("=" * 60)

            self.results["baseline_lr"].append(
                self.train_baseline_lr(
                    X_labeled, y_labeled, X_test, y_test, seed
                )
            )

            self.results["baseline_rf"].append(
                self.train_baseline_rf(
                    X_labeled, y_labeled, X_test, y_test, seed
                )
            )

            self.results["ssl_self_training"].append(
                self.train_ssl(
                    X_labeled, y_labeled,
                    X_unlabeled,
                    X_test, y_test,
                    seed
                )
            )

        self.save_results()

    # -------------------------------------------------
    # Save Results
    # -------------------------------------------------
    def save_results(self):
        output_path = Path(__file__).parent.parent / "logs" / "results.json"

        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=4)

        logger.info(f"Results saved to {output_path}")


# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    src_dir = Path(__file__).parent
    data_dir = src_dir.parent / "data"

    trainer = SSLTrainer(
        labeled_path=data_dir / "ev_labeled.csv",
        unlabeled_path=data_dir / "ev_unlabeled.csv",
        test_path=data_dir / "ev_test.csv",
        random_seeds=[42, 123, 456]
    )

    trainer.run()


if __name__ == "__main__":
    main()