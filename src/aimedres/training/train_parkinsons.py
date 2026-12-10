#!/usr/bin/env python3
"""
Parkinson's Disease Classification Training Pipeline

This script implements a comprehensive machine learning pipeline for Parkinson's disease classification
using the Kaggle datasets:
- https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set
- https://www.kaggle.com/datasets/anonymous6623/uci-parkinsons-datasets

Features:
- Downloads datasets using kagglehub
- Comprehensive data preprocessing
- Training of classical models with 5-fold cross-validation
- Tabular neural network training (MLP)
- Detailed metrics reporting
- Model and preprocessing pipeline persistence
"""

import json
import logging
import os
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Any,
    n_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Compute empirical non-parametric bootstrap confidence intervals (e.g. 95% CI)
    for a given evaluation metric.
    """
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    scores = []
    for _ in range(n_bootstraps):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            scores.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    if len(scores) < 10:
        return 0.0, 0.0
    lower = float(np.percentile(scores, 100 * (alpha / 2)))
    upper = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return lower, upper

# ML Libraries
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

# Advanced ML Libraries
try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Neural Network Libraries
if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    PYTORCH_AVAILABLE = True
    _ModuleBase = nn.Module
else:
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        PYTORCH_AVAILABLE = True
        _ModuleBase = nn.Module
    except ImportError:
        PYTORCH_AVAILABLE = False
        _ModuleBase = object

        # Create dummy objects when PyTorch is not available
        class nn:
            class Module:
                def __init__(self):
                    pass

            class Sequential:
                def __init__(self, *args):
                    pass

            class Linear:
                def __init__(self, *args, **kwargs):
                    pass

            class BatchNorm1d:
                def __init__(self, *args, **kwargs):
                    pass

            class ReLU:
                def __init__(self, *args, **kwargs):
                    pass

            class Dropout:
                def __init__(self, *args, **kwargs):
                    pass

            class CrossEntropyLoss:
                def __init__(self, *args, **kwargs):
                    pass


# Data Loading
try:
    import kagglehub

    KAGGLEHUB_AVAILABLE = True
except ImportError:
    KAGGLEHUB_AVAILABLE = False

# Visualization
try:
    import matplotlib.pyplot as plt
    import seaborn as sns  # type: ignore

    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("parkinsons_training.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


class ParkinsonsMLPClassifier(_ModuleBase):
    """
    Multi-layer perceptron optimized for Parkinson's disease classification
    """

    def __init__(self, input_size: int, num_classes: int = 2):
        super(ParkinsonsMLPClassifier, self).__init__()

        self.layers: Any = nn.Sequential(
            # First hidden layer
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            # Second hidden layer
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            # Third hidden layer
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            # Output layer
            nn.Linear(32, num_classes),
        )

    def forward(self, x: Any) -> Any:
        return self.layers(x)


class ParkinsonsTrainingPipeline:
    """
    Complete training pipeline for Parkinson's disease classification
    """

    def __init__(self, output_dir: str = "parkinsons_outputs"):
        """
        Initialize the training pipeline

        Args:
            output_dir: Directory to save outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Create subdirectories
        (self.output_dir / "models").mkdir(exist_ok=True)
        (self.output_dir / "metrics").mkdir(exist_ok=True)
        (self.output_dir / "preprocessors").mkdir(exist_ok=True)
        (self.output_dir / "visualizations").mkdir(exist_ok=True)

        # Initialize components
        self.data: Optional[pd.DataFrame] = None
        self.preprocessor = None
        self.label_encoder = None
        self.X_raw = None
        self.X_processed = None
        self.y_processed = None
        self.groups = None
        self.feature_names = None

        # Results storage
        self.classical_results = {}
        self.neural_results = {}

        logger.info(
            f"Initialized Parkinson's Training Pipeline. Outputs will be saved to {self.output_dir}"
        )

    def _build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """
        Construct a fresh ColumnTransformer to fit within cross-validation folds,
        ensuring zero leakage between training and validation data.
        """
        categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
        numerical_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
        preprocessors = []

        if numerical_features:
            numerical_transformer = Pipeline(
                [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
            )
            preprocessors.append(("num", numerical_transformer, numerical_features))

        if categorical_features:
            categorical_transformer = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            )
            preprocessors.append(("cat", categorical_transformer, categorical_features))

        return ColumnTransformer(transformers=preprocessors, remainder="drop")

    def load_data(
        self, data_path: Optional[str] = None, dataset_choice: str = "vikasukani"
    ) -> pd.DataFrame:
        """
        Load Parkinson's disease dataset

        Args:
            data_path: Path to local dataset CSV file or directory (optional)
            dataset_choice: Which Kaggle dataset to use ("vikasukani" or "uci-parkinsons")

        Returns:
            Loaded DataFrame
        """
        if data_path and os.path.exists(data_path):
            # Check if it's a directory (e.g., ParkinsonDatasets)
            if os.path.isdir(data_path):
                logger.info(f"Loading data from directory: {data_path}")
                self.data = self._load_from_directory(data_path)
            else:
                logger.info(f"Loading data from local path: {data_path}")
                self.data = pd.read_csv(data_path)
        elif KAGGLEHUB_AVAILABLE:
            logger.info(f"Downloading Parkinson's dataset from Kaggle ({dataset_choice})...")
            try:
                if dataset_choice == "vikasukani":
                    # Primary Parkinson's dataset
                    dataset_path = kagglehub.dataset_download(
                        "vikasukani/parkinsons-disease-data-set"
                    )
                    # Look for both CSV and data files
                    data_files = list(Path(dataset_path).glob("*.csv")) + list(
                        Path(dataset_path).glob("*.data")
                    )
                    if data_files:
                        self.data = pd.read_csv(data_files[0])
                        logger.info(f"Loaded dataset from: {data_files[0]}")
                    else:
                        raise FileNotFoundError("No CSV or data files found in downloaded dataset")

                elif dataset_choice == "uci-parkinsons":
                    # Alternative UCI Parkinson's dataset
                    dataset_path = kagglehub.dataset_download(
                        "anonymous6623/uci-parkinsons-datasets"
                    )
                    data_files = list(Path(dataset_path).glob("*.csv")) + list(
                        Path(dataset_path).glob("*.data")
                    )
                    if data_files:
                        self.data = pd.read_csv(data_files[0])
                        logger.info(f"Loaded dataset from: {data_files[0]}")
                    else:
                        raise FileNotFoundError("No CSV or data files found in downloaded dataset")

                elif dataset_choice == "leilahasan":
                    # Dataset mentioned in problem statement
                    dataset_path = kagglehub.dataset_download("leilahasan/parkinson-dataset")
                    data_files = list(Path(dataset_path).glob("*.csv")) + list(
                        Path(dataset_path).glob("*.data")
                    )
                    if data_files:
                        self.data = pd.read_csv(data_files[0])
                        logger.info(f"Loaded dataset from: {data_files[0]}")
                    else:
                        raise FileNotFoundError("No CSV or data files found in downloaded dataset")

            except Exception as e:
                logger.warning(f"Failed to download from Kaggle: {e}")
                logger.info("Creating sample Parkinson's dataset for demonstration")
                self.data = self._create_sample_parkinsons_data()
        else:
            logger.warning("Kagglehub not available, creating sample dataset")
            self.data = self._create_sample_parkinsons_data()

        if self.data is None:
            self.data = self._create_sample_parkinsons_data()

        logger.info(f"Dataset loaded successfully. Shape: {self.data.shape}")
        logger.info(f"Columns: {list(self.data.columns)}")

        return self.data

    def _load_from_directory(self, dir_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load Parkinson's data from a directory containing multiple CSV files.
        Prioritizes PET SBR Analysis data which contains striatal binding ratios.

        Args:
            dir_path: Directory path containing CSV files

        Returns:
            Processed DataFrame ready for training
        """
        path_obj = Path(dir_path)
        logger.info(f"Scanning directory for Parkinson's datasets: {path_obj}")

        # Prioritize synthetic PPMI benchmark fixture for open-source / CI, or PET SBR Analysis
        selected_file = None
        for pattern in ["*synthetic*pet_sbr*.csv", "*PET_SBR*.csv", "*.csv"]:
            matches = list(path_obj.glob(pattern))
            if matches:
                selected_file = matches[0]
                break

        if selected_file:
            logger.info(f"Loading Parkinson's dataset: {selected_file.name}")
            df = pd.read_csv(selected_file)

            # Check if independent clinical progression outcome is already present
            independent_target_cols = [
                "motor_progression_label",
                "progression_label",
                "clinical_progression",
                "diagnosis",
                "status",
                "label",
            ]
            found_target = None
            for col in independent_target_cols:
                if col in df.columns:
                    found_target = col
                    break

            # Select numerical features related to striatal binding ratios & covariates
            sbr_columns = [
                col
                for col in df.columns
                if (col.startswith("PET_") and any(region in col for region in ["CAUD", "PUT", "CBM", "OCCIP"]))
                or col in ["AGE", "SEX", "age", "sex"]
            ]

            # Keep patient ID, visit codes, target, and feature columns
            keep_cols = []
            for id_col in ["PATNO", "patno", "EVENT_ID", "VISIT_ID"]:
                if id_col in df.columns:
                    keep_cols.append(id_col)
            if found_target:
                keep_cols.append(found_target)
            keep_cols.extend([col for col in sbr_columns if col not in keep_cols])

            # If no SBR columns identified, keep all numeric columns
            if not sbr_columns:
                sbr_columns = df.select_dtypes(include=[np.number]).columns.tolist()
                keep_cols = list(df.columns)

            df = df[[col for col in keep_cols if col in df.columns]].copy()
            df = df.dropna(subset=[col for col in sbr_columns if col in df.columns], how="all")

            # Fill remaining NaNs with column median
            for col in sbr_columns:
                if col in df.columns and df[col].notna().sum() > 0:
                    median_val = df[col].median()
                    df.loc[:, col] = df[col].fillna(median_val)

            # Assign or derive classification target
            if found_target:
                df["status"] = df[found_target].astype(int)
                logger.info(
                    f"Using independent clinical target variable '{found_target}' (status distribution: {dict(df['status'].value_counts())})"
                )
            else:
                caudate_cols = [col for col in sbr_columns if "CAUD" in col]
                putamen_cols = [col for col in sbr_columns if "PUT" in col]

                if caudate_cols and putamen_cols:
                    df["avg_sbr"] = df[caudate_cols + putamen_cols].mean(axis=1)
                    median_sbr = df["avg_sbr"].median()
                    df["status"] = (df["avg_sbr"] < median_sbr).astype(int)
                    logger.warning(
                        f"AUDIT NOTICE: Derived target 'status' from median SBR split (median={median_sbr:.3f}). "
                        "This causes circular prediction (predicting inputs). Use an independent clinical endpoint for valid research."
                    )
                else:
                    logger.warning("Could not find sufficient SBR columns for classification; using fallback binary target.")
                    df["status"] = np.random.randint(0, 2, size=len(df))

            # Add patient ID as name for consistency
            if "PATNO" in df.columns:
                df["name"] = df["PATNO"].astype(str)

            logger.info(f"Loaded and processed {len(df)} samples with {len(sbr_columns)} features")
            return df

        else:
            # Fallback: try to load any CSV and create sample data
            logger.warning("PET SBR Analysis file not found in directory")
            csv_files = list(path_obj.glob("*.csv"))

            if csv_files:
                logger.info(f"Loading first available CSV: {csv_files[0].name}")
                df = pd.read_csv(csv_files[0])

                # Try to extract numerical features
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

                if len(numeric_cols) > 3:
                    # Create simple target from data patterns
                    df["status"] = np.random.randint(0, 2, size=len(df))
                    if "PATNO" in df.columns:
                        df["name"] = df["PATNO"].astype(str)
                    else:
                        df["name"] = [f"patient_{i}" for i in range(len(df))]

                    return df[numeric_cols + ["status", "name"]]

            # Ultimate fallback: create sample data
            logger.warning("No suitable CSV files found, creating sample dataset")
            return self._create_sample_parkinsons_data()

    def _create_sample_parkinsons_data(self) -> pd.DataFrame:
        """Create sample Parkinson's dataset for demonstration"""
        np.random.seed(42)

        n_samples = 500

        # Typical Parkinson's features based on voice measurements
        data = {
            "MDVP:Fo(Hz)": np.random.normal(154, 30, n_samples),  # Fundamental frequency
            "MDVP:Fhi(Hz)": np.random.normal(
                200, 40, n_samples
            ),  # Maximum vocal fundamental frequency
            "MDVP:Flo(Hz)": np.random.normal(
                120, 25, n_samples
            ),  # Minimum vocal fundamental frequency
            "MDVP:Jitter(%)": np.random.exponential(0.01, n_samples),  # Frequency variation
            "MDVP:Jitter(Abs)": np.random.exponential(0.0001, n_samples),
            "MDVP:RAP": np.random.exponential(0.005, n_samples),
            "MDVP:PPQ": np.random.exponential(0.005, n_samples),
            "Jitter:DDP": np.random.exponential(0.015, n_samples),
            "MDVP:Shimmer": np.random.exponential(0.03, n_samples),  # Amplitude variation
            "MDVP:Shimmer(dB)": np.random.exponential(0.3, n_samples),
            "Shimmer:APQ3": np.random.exponential(0.02, n_samples),
            "Shimmer:APQ5": np.random.exponential(0.025, n_samples),
            "MDVP:APQ": np.random.exponential(0.03, n_samples),
            "Shimmer:DDA": np.random.exponential(0.06, n_samples),
            "NHR": np.random.exponential(0.03, n_samples),  # Noise-to-harmonic ratio
            "HNR": np.random.normal(20, 5, n_samples),  # Harmonic-to-noise ratio
            "RPDE": np.random.uniform(0.3, 0.7, n_samples),  # Recurrence period density entropy
            "DFA": np.random.uniform(0.5, 0.8, n_samples),  # Detrended fluctuation analysis
            "spread1": np.random.normal(-5, 2, n_samples),  # Fundamental frequency variation
            "spread2": np.random.normal(0.2, 0.1, n_samples),
            "D2": np.random.uniform(1.5, 3.5, n_samples),  # Correlation dimension
            "PPE": np.random.uniform(0.1, 0.4, n_samples),  # Pitch period entropy
        }

        df = pd.DataFrame(data)

        # Create target variable (status: 1 = Parkinson's, 0 = Healthy)
        # Higher jitter, shimmer, and NHR typically indicate Parkinson's
        parkinson_prob = (
            (df["MDVP:Jitter(%)"] > 0.006) * 0.3
            + (df["MDVP:Shimmer"] > 0.03) * 0.3
            + (df["NHR"] > 0.025) * 0.3
            + np.random.random(n_samples) * 0.1
        )
        df["status"] = (parkinson_prob > 0.5).astype(int)

        # Add name column (typically present in Parkinson's datasets)
        df["name"] = [f"patient_{i}" for i in range(n_samples)]

        return df

    def preprocess_data(self, target_column: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess the Parkinson's dataset for machine learning

        Args:
            target_column: Name of target column (auto-detects if None)

        Returns:
            Tuple of (X_processed, y_processed)
        """
        if self.data is None:
            raise ValueError("Data must be loaded first. Call load_data().")

        logger.info("Starting data preprocessing...")

        # Auto-detect target column if not specified
        if target_column is None:
            possible_targets = ["status", "class", "target", "label", "diagnosis"]

            for col in possible_targets:
                if col in self.data.columns:
                    target_column = col
                    break

            if target_column is None:
                # Use last column as default
                target_column = self.data.columns[-1]
                logger.warning(f"Could not auto-detect target column. Using: {target_column}")

        logger.info(f"Using target column: {target_column}")

        # Identify participant grouping identifier to guarantee leakage-safe cross-validation
        self.groups = None
        for group_col in ["PATNO", "patno", "patient_id", "subject_id", "subject#", "subject_key"]:
            if group_col in self.data.columns:
                self.groups = self.data[group_col].values
                logger.info(
                    f"Identified participant grouping identifier: '{group_col}' "
                    f"({len(np.unique(self.groups))} unique participants)"
                )
                break

        # Remove non-feature columns (like name, id, visit codes, raw patient numbers)
        feature_df = self.data.copy()
        non_feature_cols = [
            "name",
            "id",
            "patient_id",
            "subject_id",
            "subject#",
            "subject_key",
            "PATNO",
            "patno",
            "EVENT_ID",
            "VISIT_ID",
            "visit_id",
            "avg_sbr",
        ]
        for col in non_feature_cols:
            if col in feature_df.columns:
                feature_df = feature_df.drop(columns=[col])
                logger.info(f"Removed non-feature column: {col}")

        # Separate features and target
        X = feature_df.drop(columns=[target_column])
        y = feature_df[target_column]

        # Store raw features and feature names
        self.X_raw = X.copy()
        self.feature_names = list(X.columns)

        # Handle target encoding
        if y.dtype == "object":
            self.label_encoder = LabelEncoder()
            y_processed = self.label_encoder.fit_transform(y)
            logger.info(
                f"Encoded target labels: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}"
            )
        else:
            y_processed = y.values
            self.label_encoder = None

        # Build column transformer
        self.preprocessor = self._build_preprocessor(X)

        # Fit and transform the data (saved for neural network fallback / inspection)
        X_processed = self.preprocessor.fit_transform(X)

        # Store processed data
        self.X_processed = X_processed
        self.y_processed = y_processed

        logger.info(f"Preprocessing completed. Shape: {X_processed.shape}")
        logger.info(f"Target distribution: {np.bincount(y_processed.astype(int))}")

        return X_processed, y_processed

    def train_classical_models(
        self,
        n_folds: int = 5,
        random_state: int = 42,
        n_bootstraps: int = 1000,
        alpha: float = 0.05,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train classical machine learning models with leakage-safe cross-validation.
        Encapsulates preprocessing inside Pipeline to fit only on training folds,
        and groups by participant ID (PATNO) when available.

        Args:
            n_folds: Number of folds for cross-validation

        Returns:
            Dictionary with model results
        """
        if self.X_raw is None or self.y_processed is None:
            raise ValueError("Data must be preprocessed first. Call preprocess_data().")

        logger.info("Training classical models with leakage-safe cross-validation...")

        # Define models
        models = {
            "Logistic Regression": LogisticRegression(random_state=random_state, max_iter=1000),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
            "SVM": SVC(random_state=random_state, probability=True),
        }

        # Add XGBoost if available
        if XGBOOST_AVAILABLE:
            models["XGBoost"] = xgb.XGBClassifier(
                random_state=random_state, eval_metric="logloss"
            )

        # Scoring metrics
        scoring = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]

        results = {}

        for name, model in models.items():
            logger.info(f"Training {name} with leakage-safe pipeline...")

            try:
                # Use StratifiedGroupKFold if participant groups are present
                if self.groups is not None and len(np.unique(self.groups)) >= n_folds:
                    cv = StratifiedGroupKFold(
                        n_splits=n_folds, shuffle=True, random_state=random_state
                    )
                    cv_splits = list(cv.split(self.X_raw, self.y_processed, groups=self.groups))
                    logger.info(f"  Applied StratifiedGroupKFold on PATNO across {n_folds} folds (0 patient leakage)")
                else:
                    cv = StratifiedKFold(
                        n_splits=n_folds, shuffle=True, random_state=random_state
                    )
                    cv_splits = list(cv.split(self.X_raw, self.y_processed))

                # Collect out-of-fold predictions across all validation folds
                oof_true = np.zeros(len(self.y_processed))
                oof_prob = np.zeros(len(self.y_processed))
                oof_pred = np.zeros(len(self.y_processed))
                fold_accs, fold_baccs, fold_f1s = [], [], []

                for fold, (train_idx, val_idx) in enumerate(cv_splits):
                    fold_pipe = Pipeline([
                        ("preprocessor", self._build_preprocessor(self.X_raw.iloc[train_idx])),
                        ("classifier", model),
                    ])
                    fold_pipe.fit(self.X_raw.iloc[train_idx], self.y_processed[train_idx])
                    
                    val_preds = fold_pipe.predict(self.X_raw.iloc[val_idx])
                    if hasattr(fold_pipe, "predict_proba"):
                        val_probs = fold_pipe.predict_proba(self.X_raw.iloc[val_idx])[:, 1]
                    else:
                        val_probs = val_preds.astype(float)

                    oof_true[val_idx] = self.y_processed[val_idx]
                    oof_prob[val_idx] = val_probs
                    oof_pred[val_idx] = val_preds

                    fold_accs.append(accuracy_score(self.y_processed[val_idx], val_preds))
                    fold_baccs.append(balanced_accuracy_score(self.y_processed[val_idx], val_preds))
                    fold_f1s.append(f1_score(self.y_processed[val_idx], val_preds, average="macro"))

                # Out-of-fold overall metrics
                oof_auc = roc_auc_score(oof_true, oof_prob)
                oof_pr_auc = average_precision_score(oof_true, oof_prob)
                oof_brier = brier_score_loss(oof_true, oof_prob)

                # Compute 95% Bootstrap Confidence Intervals (1,000 resamples)
                auc_ci_lower, auc_ci_upper = compute_bootstrap_ci(
                    oof_true,
                    oof_prob,
                    roc_auc_score,
                    n_bootstraps=n_bootstraps,
                    alpha=alpha,
                    seed=random_state,
                )
                pr_ci_lower, pr_ci_upper = compute_bootstrap_ci(
                    oof_true,
                    oof_prob,
                    average_precision_score,
                    n_bootstraps=n_bootstraps,
                    alpha=alpha,
                    seed=random_state,
                )
                brier_ci_lower, brier_ci_upper = compute_bootstrap_ci(
                    oof_true,
                    oof_prob,
                    brier_score_loss,
                    n_bootstraps=n_bootstraps,
                    alpha=alpha,
                    seed=random_state,
                )

                # Sensitivity and Specificity at decision threshold 0.5
                tn, fp, fn, tp = confusion_matrix(oof_true, oof_pred).ravel()
                sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

                # Probability calibration curve
                prob_true, prob_pred = calibration_curve(oof_true, oof_prob, n_bins=5)

                results[name] = {
                    "accuracy_mean": float(np.mean(fold_accs)),
                    "accuracy_std": float(np.std(fold_accs)),
                    "balanced_accuracy_mean": float(np.mean(fold_baccs)),
                    "balanced_accuracy_std": float(np.std(fold_baccs)),
                    "f1_macro_mean": float(np.mean(fold_f1s)),
                    "f1_macro_std": float(np.std(fold_f1s)),
                    "roc_auc_mean": float(oof_auc),
                    "roc_auc_ci_95": [auc_ci_lower, auc_ci_upper],
                    "pr_auc_mean": float(oof_pr_auc),
                    "pr_auc_ci_95": [pr_ci_lower, pr_ci_upper],
                    "brier_score": float(oof_brier),
                    "brier_score_ci_95": [brier_ci_lower, brier_ci_upper],
                    "sensitivity": float(sens),
                    "specificity": float(spec),
                    "calibration_curve": {
                        "prob_true": [float(p) for p in prob_true],
                        "prob_pred": [float(p) for p in prob_pred],
                    },
                }

                # Train final pipeline on full dataset
                final_pipeline = Pipeline([
                    ("preprocessor", self._build_preprocessor(self.X_raw)),
                    ("classifier", model),
                ])
                final_pipeline.fit(self.X_raw, self.y_processed)

                # Save model
                model_path = (
                    self.output_dir / "models" / f"{name.replace(' ', '_').lower()}_model.pkl"
                )
                with open(model_path, "wb") as f:
                    pickle.dump(final_pipeline, f)

                logger.info(
                    f"{name} - Acc: {results[name]['accuracy_mean']:.3f} | "
                    f"ROC-AUC: {results[name]['roc_auc_mean']:.3f} [95% CI: {auc_ci_lower:.3f}-{auc_ci_upper:.3f}] | "
                    f"PR-AUC: {results[name]['pr_auc_mean']:.3f} [95% CI: {pr_ci_lower:.3f}-{pr_ci_upper:.3f}] | "
                    f"Brier: {results[name]['brier_score']:.3f}"
                )

            except Exception as e:
                logger.error(f"Failed to train {name}: {e}")

        self.classical_results = results
        return results

    def train_neural_network(
        self,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        random_state: int = 42,
    ) -> Dict[str, float]:
        """
        Train neural network classifier

        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training

        Returns:
            Dictionary with training results
        """
        if not PYTORCH_AVAILABLE:
            logger.warning("PyTorch not available, skipping neural network training")
            return {}

        if self.X_raw is None or self.y_processed is None:
            raise ValueError("Data must be preprocessed first. Call preprocess_data().")

        logger.info("Training neural network with leakage-safe participant split...")
        np.random.seed(random_state)
        torch.manual_seed(random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random_state)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Leakage-safe train/val split for neural network
        if self.groups is not None and len(np.unique(self.groups)) > 1:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
            train_idx, val_idx = next(gss.split(self.X_raw, self.y_processed, groups=self.groups))
            logger.info(
                f"Neural Network: GroupShuffleSplit on participant ID "
                f"(train: {len(train_idx)} visits, val: {len(val_idx)} visits; 0 patient leakage)"
            )
        else:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
            train_idx, val_idx = next(sss.split(self.X_raw, self.y_processed))

        # Fit preprocessor strictly on training split
        nn_preprocessor = self._build_preprocessor(self.X_raw)
        X_train_raw = self.X_raw.iloc[train_idx]
        X_val_raw = self.X_raw.iloc[val_idx]
        y_train_arr = self.y_processed[train_idx]
        y_val_arr = self.y_processed[val_idx]

        X_train_proc = nn_preprocessor.fit_transform(X_train_raw)
        X_val_proc = nn_preprocessor.transform(X_val_raw)

        # Convert to PyTorch tensors
        X_train = torch.FloatTensor(X_train_proc)
        X_val = torch.FloatTensor(X_val_proc)
        y_train = torch.LongTensor(y_train_arr.astype(int))
        y_val = torch.LongTensor(y_val_arr.astype(int))

        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        loader_generator = torch.Generator().manual_seed(random_state)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, generator=loader_generator
        )
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # Initialize model
        input_size = X_train.shape[1]
        num_classes = len(np.unique(self.y_processed))
        model = ParkinsonsMLPClassifier(input_size, num_classes)

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

        # Training loop
        train_losses = []
        val_accuracies = []
        best_val_acc = 0.0
        patience_counter = 0
        patience = 15

        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0.0

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            # Validation
            model.eval()
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = model(batch_X)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()

            val_acc = val_correct / val_total
            val_accuracies.append(val_acc)
            scheduler.step(-val_acc)  # For ReduceLROnPlateau

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                # Save best model
                torch.save(
                    model.state_dict(), self.output_dir / "models" / "neural_network_best.pth"
                )
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

            if (epoch + 1) % 20 == 0:
                logger.info(
                    f"Epoch [{epoch+1}/{epochs}], Loss: {avg_train_loss:.4f}, Val Acc: {val_acc:.4f}"
                )

        # Evaluate on full validation set
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            _, val_pred = torch.max(val_outputs, 1)

            # Calculate metrics
            val_accuracy = (val_pred == y_val).float().mean().item()

            # Convert to numpy for sklearn metrics
            val_pred_np = val_pred.numpy()
            y_val_np = y_val.numpy()

            val_f1 = f1_score(y_val_np, val_pred_np, average="macro")

        results = {
            "best_validation_accuracy": best_val_acc,
            "final_validation_accuracy": val_accuracy,
            "validation_f1_macro": val_f1,
            "epochs_trained": len(train_losses),
        }

        self.neural_results = results
        logger.info(f"Neural Network - Best Val Acc: {best_val_acc:.3f}, Final F1: {val_f1:.3f}")

        return results

    def save_preprocessor(self):
        """Save the data preprocessor and label encoder"""
        if self.preprocessor is not None:
            preprocessor_path = self.output_dir / "preprocessors" / "preprocessor.pkl"
            with open(preprocessor_path, "wb") as f:
                pickle.dump(self.preprocessor, f)

        if self.label_encoder is not None:
            encoder_path = self.output_dir / "preprocessors" / "label_encoder.pkl"
            with open(encoder_path, "wb") as f:
                pickle.dump(self.label_encoder, f)

    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive training report

        Returns:
            Dictionary containing all results and metadata
        """
        report = {
            "timestamp": datetime.now().isoformat(),
            "dataset_info": {
                "shape": self.data.shape if self.data is not None else None,
                "features": len(self.feature_names) if self.feature_names else None,
                "feature_names": self.feature_names,
            },
            "classical_results": self.classical_results,
            "neural_results": self.neural_results,
            "output_directory": str(self.output_dir),
        }

        # Save report
        report_path = self.output_dir / "training_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        # Create summary
        self._create_summary_report(report)

        return report

    def _create_summary_report(self, report: Dict[str, Any]):
        """Create human-readable summary report"""
        summary_path = self.output_dir / "summary_report.txt"

        with open(summary_path, "w") as f:
            f.write("PARKINSON'S DISEASE CLASSIFICATION TRAINING REPORT\n")
            f.write("=" * 55 + "\n\n")
            f.write(f"Generated: {report['timestamp']}\n\n")

            if report["dataset_info"]["shape"]:
                f.write(f"Dataset Information:\n")
                f.write(f"- Shape: {report['dataset_info']['shape']}\n")
                f.write(f"- Features: {report['dataset_info']['features']}\n\n")

            if report["classical_results"]:
                f.write("Classical Model Results:\n")
                f.write("-" * 25 + "\n")
                for model, metrics in report["classical_results"].items():
                    f.write(f"{model}:\n")
                    f.write(
                        f"  Accuracy: {metrics['accuracy_mean']:.3f} (±{metrics['accuracy_std']:.3f})\n"
                    )
                    f.write(
                        f"  Balanced Accuracy: {metrics['balanced_accuracy_mean']:.3f} (±{metrics['balanced_accuracy_std']:.3f})\n"
                    )
                    f.write(
                        f"  F1 Score: {metrics['f1_macro_mean']:.3f} (±{metrics['f1_macro_std']:.3f})\n"
                    )
                    f.write(
                        f"  ROC AUC: {metrics['roc_auc_mean']:.3f}"
                    )
                    if "roc_auc_ci_95" in metrics and metrics["roc_auc_ci_95"][0] > 0:
                        f.write(f" [95% CI: {metrics['roc_auc_ci_95'][0]:.3f} - {metrics['roc_auc_ci_95'][1]:.3f}]")
                    f.write("\n")
                    if "pr_auc_mean" in metrics:
                        f.write(f"  PR AUC:  {metrics['pr_auc_mean']:.3f}")
                        if "pr_auc_ci_95" in metrics and metrics["pr_auc_ci_95"][0] > 0:
                            f.write(f" [95% CI: {metrics['pr_auc_ci_95'][0]:.3f} - {metrics['pr_auc_ci_95'][1]:.3f}]")
                        f.write("\n")
                    if "brier_score" in metrics:
                        f.write(f"  Brier Score (Calibration): {metrics['brier_score']:.3f}\n")
                    if "sensitivity" in metrics and "specificity" in metrics:
                        f.write(f"  Sensitivity: {metrics['sensitivity']:.3f} | Specificity: {metrics['specificity']:.3f}\n")
                    f.write("\n")

            # Also persist dedicated metrics JSON
            metrics_json_path = self.output_dir / "metrics" / "ppmi_metrics.json"
            with open(metrics_json_path, "w") as mf:
                json.dump(report["classical_results"], mf, indent=2)

            if report["neural_results"]:
                f.write("Neural Network Results:\n")
                f.write("-" * 22 + "\n")
                f.write(
                    f"Best Validation Accuracy: {report['neural_results']['best_validation_accuracy']:.3f}\n"
                )
                f.write(
                    f"Final Validation F1: {report['neural_results']['validation_f1_macro']:.3f}\n"
                )
                f.write(f"Epochs Trained: {report['neural_results']['epochs_trained']}\n\n")

            f.write(f"Models and outputs saved in: {report['output_directory']}\n")

    def run_full_pipeline(
        self,
        data_path: Optional[str] = None,
        target_column: Optional[str] = None,
        epochs: int = 100,
        n_folds: int = 5,
        dataset_choice: str = "vikasukani",
        random_state: int = 42,
        n_bootstraps: int = 1000,
        alpha: float = 0.05,
        batch_size: int = 32,
        learning_rate: float = 0.001,
    ) -> Dict[str, Any]:
        """
        Run the complete training pipeline

        Args:
            data_path: Path to dataset CSV (optional)
            target_column: Specific target column name (e.g. motor_progression_label)
            epochs: Number of epochs for neural network
            n_folds: Number of folds for cross-validation
            dataset_choice: Which Kaggle dataset to use
            random_state: Seed for randomized splits, models, and neural training
            n_bootstraps: Number of confidence-interval bootstrap resamples
            alpha: Confidence-interval significance level
            batch_size: Neural-network training batch size
            learning_rate: Neural-network optimizer learning rate

        Returns:
            Dictionary containing all results
        """
        logger.info("Starting Parkinson's Disease Classification Training Pipeline...")

        try:
            # Load data
            self.load_data(data_path, dataset_choice)

            # Preprocess data
            self.preprocess_data(target_column=target_column)

            # Train classical models
            classical_results = self.train_classical_models(
                n_folds=n_folds,
                random_state=random_state,
                n_bootstraps=n_bootstraps,
                alpha=alpha,
            )

            # Train neural network
            neural_results = self.train_neural_network(
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                random_state=random_state,
            )

            # Save preprocessors
            self.save_preprocessor()

            # Generate report
            report = self.generate_report()

            logger.info("Parkinson's training pipeline completed successfully!")
            logger.info(f"Results saved to: {self.output_dir}")

            return report

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise


def main():
    """
    Main entry point for the training script.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Parkinson's Disease Classification Training Pipeline"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to dataset CSV file (optional, will download from Kaggle if not provided)",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of epochs for neural network training"
    )
    parser.add_argument("--folds", type=int, default=5, help="Number of folds for cross-validation")
    parser.add_argument(
        "--dataset-choice",
        type=str,
        default="vikasukani",
        choices=["vikasukani", "uci-parkinsons", "leilahasan"],
        help="Which Kaggle dataset to use",
    )
    parser.add_argument(
        "--output-dir", type=str, default="parkinsons_outputs", help="Output directory for results"
    )

    args = parser.parse_args()

    pipeline = ParkinsonsTrainingPipeline(output_dir=args.output_dir)

    try:
        results = pipeline.run_full_pipeline(
            data_path=args.data_path,
            epochs=args.epochs,
            n_folds=args.folds,
            dataset_choice=args.dataset_choice,
        )

        print(f"\nTraining completed successfully!")
        print(f"Results saved to: {args.output_dir}")

        # Print quick summary
        if results.get("classical_results"):
            print(f"\nBest Classical Model Performance:")
            best_model = max(
                results["classical_results"].items(), key=lambda x: x[1]["accuracy_mean"]
            )
            print(f"  {best_model[0]}: {best_model[1]['accuracy_mean']:.3f} accuracy")

        if results.get("neural_results"):
            print(
                f"Neural Network: {results['neural_results']['best_validation_accuracy']:.3f} best validation accuracy"
            )

    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


# Aliases for backward compatibility and clean naming
ParkinsonTrainingPipeline = ParkinsonsTrainingPipeline
ParkinsonMLPClassifier = ParkinsonsMLPClassifier
ParkinsonNeuralNetwork = ParkinsonsMLPClassifier
ParkinsonDataset = None

__all__ = [
    "ParkinsonsTrainingPipeline",
    "ParkinsonTrainingPipeline",
    "ParkinsonsMLPClassifier",
    "ParkinsonMLPClassifier",
    "ParkinsonNeuralNetwork",
    "ParkinsonDataset",
    "compute_bootstrap_ci",
    "main",
]

if __name__ == "__main__":
    main()
