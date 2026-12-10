"""
Leakage-Safe UCI Parkinson's Telemonitoring Research Pipeline (Stages A, B, and E).

Implements the prespecified, participant-level future-progression workflow defined in
docs/PARKINSONS_DATA_TRAINING_PLAN.md:
- Stage A: Reproducible descriptive data audit (zero modeling / zero tuning).
- Stage B: Participant-level table with a frozen early index window and a fixed later
  follow-up window, strict exclusion of UPDRS and future/horizon features, no-skill
  baselines (mean/median), regularized linear models (RidgeCV, ElasticNetCV), and a
  secondary shallow tree comparison (RandomForestRegressor), evaluated with whole-
  participant cross-validation and participant-level cluster bootstrap CIs.
- Stage E: Cryptographic run manifest, frozen protocol export, fold assignments,
  per-fold predictions (saved locally under git-ignored output directories), and
  LocalExperimentTracker lineage.

Research and learning use only — not clinical validation or for clinical deployment.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field, model_validator
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..tracking import LocalExperimentTracker
from .manifest import compute_file_sha256

logger = logging.getLogger(__name__)

PARSER_VERSION = "1.0.0"

ACOUSTIC_FEATURE_COLUMNS: Tuple[str, ...] = (
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "PPE",
)

DEMOGRAPHIC_COLUMNS: Tuple[str, ...] = ("age", "sex")

FORBIDDEN_PREDICTOR_COLUMNS: Tuple[str, ...] = (
    "subject#",
    "test_time",
    "motor_UPDRS",
    "total_UPDRS",
    "baseline_motor_UPDRS",
    "followup_motor_UPDRS",
    "delta_motor_UPDRS",
    "followup_separation_days",
    "index_recording_count",
    "followup_recording_count",
)

# Little et al. (2009), IEEE Trans Biomed Eng 56(4):1015-1022 (PMC3051371) Table 1
UCI_174_TABLE1_PD_TOKENS: Tuple[str, ...] = (
    "S01", "S02", "S04", "S05", "S06", "S08", "S16", "S18", "S19", "S20",
    "S21", "S22", "S24", "S25", "S26", "S27", "S32", "S33", "S34", "S35",
    "S37", "S39", "S44",
)
UCI_174_TABLE1_HEALTHY_TOKENS: Tuple[str, ...] = (
    "S07", "S10", "S13", "S17", "S42", "S43", "S49", "S50",
)


class TelemonitoringProtocolConfig(BaseModel):
    """Frozen, validated protocol configuration for UCI 189 Telemonitoring Stage B."""

    study_name: str = Field(default="uci-parkinsons-telemonitoring-stage-b")
    intended_use: str = Field(
        default=(
            "Research and methodological learning exercise only; "
            "not clinical validation, not PPMI validation, and not for clinical use."
        )
    )
    research_question: str = Field(
        default=(
            "Can speech features collected in a prespecified early index period "
            "(test_time in [-5, 30] days) predict a participant's later change in "
            "motor_UPDRS over a fixed follow-up window (test_time in [150, 220] days)?"
        )
    )

    data_path: str = Field(default="data/real_world/parkinsons_telemonitoring.csv")
    dataset_name: str = Field(default="Parkinson's Telemonitoring (UCI 189)")
    source_url: str = Field(
        default="https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring"
    )
    doi: str = Field(default="10.24432/C5ZS3N")
    license: str = Field(default="CC BY 4.0")
    attribution: str = Field(
        default=(
            "Tsanas A, Little MA, McSharry PE, Ramig LO (2010), "
            "IEEE Transactions on Biomedical Engineering, 57(4):884-893."
        )
    )
    expected_sha256: Optional[str] = Field(
        default="f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39"
    )

    index_window_min_days: float = Field(default=-5.0)
    index_window_max_days: float = Field(default=30.0)
    followup_window_min_days: float = Field(default=150.0)
    followup_window_max_days: float = Field(default=220.0)
    min_followup_separation_days: float = Field(default=120.0, gt=0.0)
    min_index_recordings: int = Field(default=1, ge=1)
    min_followup_recordings: int = Field(default=1, ge=1)

    n_folds: int = Field(default=5, ge=2, le=20)
    random_state: int = Field(default=42, ge=0)
    n_bootstraps: int = Field(default=2000, ge=100)
    alpha: float = Field(default=0.05, gt=0.0, le=0.5)

    output_dir: str = Field(default="results/uci_parkinsons_telemonitoring_stage_b")
    track_experiments: bool = Field(default=True)
    experiment_name: str = Field(default="uci_parkinsons_telemonitoring_stage_b")

    @model_validator(mode="after")
    def _validate_temporal_windows(self) -> "TelemonitoringProtocolConfig":
        if self.index_window_min_days >= self.index_window_max_days:
            raise ValueError("index_window_min_days must be strictly less than index_window_max_days")
        if self.followup_window_min_days >= self.followup_window_max_days:
            raise ValueError("followup_window_min_days must be strictly less than followup_window_max_days")
        if self.index_window_max_days >= self.followup_window_min_days:
            raise ValueError(
                "index_window_max_days must be strictly earlier than followup_window_min_days "
                "to prevent temporal overlap between predictors and outcome."
            )
        if "research" not in self.intended_use.lower():
            raise ValueError("intended_use must explicitly state research-only scope")
        return self

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "TelemonitoringProtocolConfig":
        """Load frozen protocol configuration from a versioned YAML file."""
        path = Path(yaml_path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}")

        study = raw.get("study", {})
        dataset = raw.get("dataset", {})
        protocol = raw.get("protocol", {})
        validation = raw.get("validation", {})
        output = raw.get("output", {})

        return cls(
            study_name=study.get("name", "uci-parkinsons-telemonitoring-stage-b"),
            intended_use=study.get("intended_use", ""),
            research_question=study.get("research_question", ""),
            data_path=dataset.get("local_path", "data/real_world/parkinsons_telemonitoring.csv"),
            dataset_name=dataset.get("name", "Parkinson's Telemonitoring (UCI 189)"),
            source_url=dataset.get("source_url", ""),
            doi=dataset.get("doi", "10.24432/C5ZS3N"),
            license=dataset.get("license", "CC BY 4.0"),
            attribution=dataset.get("attribution", ""),
            expected_sha256=dataset.get("expected_sha256"),
            index_window_min_days=float(protocol.get("index_window_min_days", -5.0)),
            index_window_max_days=float(protocol.get("index_window_max_days", 30.0)),
            followup_window_min_days=float(protocol.get("followup_window_min_days", 150.0)),
            followup_window_max_days=float(protocol.get("followup_window_max_days", 220.0)),
            min_followup_separation_days=float(protocol.get("min_followup_separation_days", 120.0)),
            min_index_recordings=int(protocol.get("min_index_recordings", 1)),
            min_followup_recordings=int(protocol.get("min_followup_recordings", 1)),
            n_folds=int(validation.get("n_folds", 5)),
            random_state=int(validation.get("random_state", 42)),
            n_bootstraps=int(validation.get("n_bootstraps", 2000)),
            alpha=float(validation.get("alpha", 0.05)),
            output_dir=output.get("directory", "results/uci_parkinsons_telemonitoring_stage_b"),
            track_experiments=bool(output.get("track_experiments", True)),
            experiment_name=output.get("experiment_name", "uci_parkinsons_telemonitoring_stage_b"),
        )


def _get_git_status() -> Dict[str, Any]:
    """Capture current git commit SHA and working tree cleanliness."""
    info: Dict[str, Any] = {"commit": "untracked_workspace", "is_dirty": None}
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        info["commit"] = sha
        info["is_dirty"] = bool(status)
    except Exception:
        pass
    return info


def _get_runtime_environment() -> Dict[str, str]:
    """Collect runtime Python and core scientific dependency versions."""
    deps: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "parser_version": PARSER_VERSION,
    }
    for pkg_name, mod_name in {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "sklearn",
        "pydantic": "pydantic",
        "pyyaml": "yaml",
    }.items():
        try:
            mod = __import__(mod_name)
            deps[pkg_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            deps[pkg_name] = "not_installed"
    return deps


def audit_uci_datasets(data_dir: Union[str, Path] = "data/real_world") -> Dict[str, Any]:
    """
    Stage A — Reproducible descriptive data audit across local UCI Parkinson's files.
    Produces descriptive summaries and integrity metadata only; executes no modeling.
    """
    root = Path(data_dir)
    audit: Dict[str, Any] = {
        "stage": "A_reproducible_data_audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": _get_git_status(),
        "runtime_environment": _get_runtime_environment(),
        "datasets": {},
    }

    # 1. UCI 189 Telemonitoring
    tm_path = root / "parkinsons_telemonitoring.csv"
    if tm_path.is_file():
        df = pd.read_csv(tm_path)
        subj = df.groupby("subject#").agg(
            n_rows=("test_time", "size"),
            t_min=("test_time", "min"),
            t_max=("test_time", "max"),
            motor_min=("motor_UPDRS", "min"),
            motor_max=("motor_UPDRS", "max"),
        )
        subj["span"] = subj["t_max"] - subj["t_min"]
        audit["datasets"]["uci_189_telemonitoring"] = {
            "path": str(tm_path),
            "source_url": "https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring",
            "doi": "10.24432/C5ZS3N",
            "license": "CC BY 4.0",
            "file_size_bytes": tm_path.stat().st_size,
            "sha256": compute_file_sha256(tm_path),
            "n_rows": int(len(df)),
            "n_columns": int(df.shape[1]),
            "columns": list(df.columns),
            "missing_values_total": int(df.isna().sum().sum()),
            "n_participants": int(df["subject#"].nunique()),
            "recordings_per_participant": {
                "min": int(subj["n_rows"].min()),
                "median": float(subj["n_rows"].median()),
                "max": int(subj["n_rows"].max()),
            },
            "test_time_days": {
                "min": float(df["test_time"].min()),
                "q25": float(df["test_time"].quantile(0.25)),
                "median": float(df["test_time"].median()),
                "q75": float(df["test_time"].quantile(0.75)),
                "max": float(df["test_time"].max()),
                "negative_row_count": int((df["test_time"] < 0).sum()),
                "negative_subjects": [int(s) for s in sorted(df.loc[df["test_time"] < 0, "subject#"].unique())],
            },
            "followup_span_days": {
                "min": float(subj["span"].min()),
                "median": float(subj["span"].median()),
                "max": float(subj["span"].max()),
            },
            "motor_updrs_summary": {
                "min": float(df["motor_UPDRS"].min()),
                "median": float(df["motor_UPDRS"].median()),
                "max": float(df["motor_UPDRS"].max()),
                "note": "Clinician motor_UPDRS is piecewise linearly interpolated between clinic exams.",
            },
        }

    # 2. UCI 174 Diagnostic
    diag_path = root / "parkinsons_diagnostic.csv"
    if diag_path.is_file():
        diag_raw = pd.read_csv(diag_path)
        n_diag_cols = int(diag_raw.shape[1])
        tokens = diag_raw["name"].str.extract(r"(S\d+)")[0]
        diag = diag_raw.assign(_token=tokens)
        token_status = diag.groupby("_token")["status"].nunique()
        token_counts = diag.groupby("_token").agg(n=("status", "size"), status=("status", "first"))
        observed_tokens = set(token_counts.index)
        table1_tokens = set(UCI_174_TABLE1_PD_TOKENS) | set(UCI_174_TABLE1_HEALTHY_TOKENS)
        extra_tokens = sorted(observed_tokens - table1_tokens)
        missing_tokens = sorted(table1_tokens - observed_tokens)
        audit["datasets"]["uci_174_diagnostic"] = {
            "path": str(diag_path),
            "source_url": "https://archive.ics.uci.edu/dataset/174/parkinsons",
            "doi": "10.24432/C59C74",
            "license": "CC BY 4.0",
            "file_size_bytes": diag_path.stat().st_size,
            "sha256": compute_file_sha256(diag_path),
            "n_rows": int(len(diag_raw)),
            "n_columns": n_diag_cols,
            "missing_values_total": int(diag_raw.isna().sum().sum()),
            "distinct_sxx_tokens": int(len(observed_tokens)),
            "status_by_token_counts": {
                "pd_1": int((token_counts["status"] == 1).sum()),
                "healthy_0": int((token_counts["status"] == 0).sum()),
            },
            "all_tokens_single_status": bool((token_status == 1).all()),
            "discrepancy_resolution": {
                "uci_documented_subjects": 31,
                "table1_pmc3051371_subjects": len(table1_tokens),
                "csv_distinct_sxx_tokens": len(observed_tokens),
                "tokens_in_csv_not_in_table1": extra_tokens,
                "tokens_in_table1_not_in_csv": missing_tokens,
                "rows_in_extra_tokens": int(diag["_token"].isin(extra_tokens).sum()),
                "rows_in_table1_verified_tokens": int(diag["_token"].isin(table1_tokens).sum()),
                "modeling_status": (
                    "Paused pending decision: S31 (6 rows, status=1) is absent from Table 1 "
                    "of Little et al. (2009, PMC3051371). Any future Stage C run must group "
                    "by Sxx and report sensitivity with S31 excluded (31 verified subjects, 189 rows)."
                ),
            },
        }

    # 3. UCI 245 Daphnet
    daph_path = root / "daphnet_freezing_of_gait.zip"
    if daph_path.is_file():
        with zipfile.ZipFile(daph_path) as zf:
            names = zf.namelist()
            dataset_txts = sorted(n for n in names if n.endswith(".txt") and "dataset/" in n.lower())
            subjects = sorted({Path(n).name[:3] for n in dataset_txts})
        audit["datasets"]["uci_245_daphnet"] = {
            "path": str(daph_path),
            "source_url": "https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait",
            "doi": "10.24432/C56K78",
            "license": "CC BY 4.0",
            "file_size_bytes": daph_path.stat().st_size,
            "sha256": compute_file_sha256(daph_path),
            "zip_entries": len(names),
            "dataset_txt_files": len(dataset_txts),
            "n_participants": len(subjects),
            "participants": subjects,
            "modeling_status": "Deferred to optional Stage D wearable event-detection track.",
        }

    return audit


def build_participant_progression_table(
    df: pd.DataFrame,
    config: TelemonitoringProtocolConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, np.ndarray, Dict[str, Any]]:
    """
    Construct a strict 1-row-per-participant future-progression table from longitudinal
    UCI 189 Telemonitoring recordings under a frozen protocol.

    Guarantees:
    - Predictors (X) are computed ONLY from rows with
      index_window_min_days <= test_time <= index_window_max_days.
    - Outcome (y = delta_motor_UPDRS) = latest motor_UPDRS in followup window minus
      earliest motor_UPDRS in index window.
    - No UPDRS score, no test_time, no recording count, and no future information
      appears in X.

    Returns:
        (participant_table, X, y, participant_ids, cohort_summary)
    """
    required_cols = {"subject#", "test_time", "motor_UPDRS", "total_UPDRS", *DEMOGRAPHIC_COLUMNS, *ACOUSTIC_FEATURE_COLUMNS}
    missing = sorted(required_cols.difference(df.columns))
    if missing:
        raise ValueError(f"Telemonitoring dataframe missing required columns: {missing}")

    records: List[Dict[str, Any]] = []
    exclusions: List[Dict[str, Any]] = []

    for subject_id, grp in df.groupby("subject#", sort=True):
        grp_sorted = grp.sort_values("test_time", kind="mergesort")

        index_rows = grp_sorted[
            (grp_sorted["test_time"] >= config.index_window_min_days)
            & (grp_sorted["test_time"] <= config.index_window_max_days)
        ]
        followup_rows = grp_sorted[
            (grp_sorted["test_time"] >= config.followup_window_min_days)
            & (grp_sorted["test_time"] <= config.followup_window_max_days)
        ]

        if len(index_rows) < config.min_index_recordings:
            exclusions.append({
                "subject#": int(subject_id),
                "reason": f"insufficient_index_recordings ({len(index_rows)} < {config.min_index_recordings})",
            })
            continue
        if len(followup_rows) < config.min_followup_recordings:
            exclusions.append({
                "subject#": int(subject_id),
                "reason": f"insufficient_followup_recordings ({len(followup_rows)} < {config.min_followup_recordings})",
            })
            continue

        t_baseline = float(index_rows.iloc[0]["test_time"])
        t_followup = float(followup_rows.iloc[-1]["test_time"])
        separation = t_followup - t_baseline
        if separation < config.min_followup_separation_days:
            exclusions.append({
                "subject#": int(subject_id),
                "reason": f"insufficient_followup_separation ({separation:.2f} < {config.min_followup_separation_days})",
            })
            continue

        baseline_motor = float(index_rows.iloc[0]["motor_UPDRS"])
        followup_motor = float(followup_rows.iloc[-1]["motor_UPDRS"])
        delta_motor = followup_motor - baseline_motor

        # Predictors strictly from index window only
        row: Dict[str, Any] = {
            "subject#": int(subject_id),
            "age": float(index_rows["age"].iloc[0]),
            "sex": float(index_rows["sex"].iloc[0]),
        }
        for col in ACOUSTIC_FEATURE_COLUMNS:
            row[f"index_mean_{col}"] = float(index_rows[col].mean())

        # Audit/outcome metadata columns (strictly kept OUT of X)
        row["t_baseline_days"] = t_baseline
        row["t_followup_days"] = t_followup
        row["followup_separation_days"] = separation
        row["index_recording_count"] = int(len(index_rows))
        row["followup_recording_count"] = int(len(followup_rows))
        row["baseline_motor_UPDRS"] = baseline_motor
        row["followup_motor_UPDRS"] = followup_motor
        row["delta_motor_UPDRS"] = delta_motor
        records.append(row)

    if not records:
        raise ValueError("No participants satisfied the frozen protocol eligibility criteria.")

    table = pd.DataFrame(records).sort_values("subject#", kind="mergesort").reset_index(drop=True)

    predictor_cols = list(DEMOGRAPHIC_COLUMNS) + [f"index_mean_{c}" for c in ACOUSTIC_FEATURE_COLUMNS]
    # Hard anti-leakage assertion
    for col in predictor_cols:
        lower = col.lower()
        if any(tok in lower for tok in ("updrs", "test_time", "subject", "followup", "delta", "count")):
            raise AssertionError(f"Leakage guard tripped: forbidden predictor column '{col}'")
        if col in FORBIDDEN_PREDICTOR_COLUMNS:
            raise AssertionError(f"Leakage guard tripped: forbidden predictor column '{col}'")

    X = table[predictor_cols].copy()
    y = table["delta_motor_UPDRS"].copy()
    groups = table["subject#"].to_numpy(dtype=int)

    if len(np.unique(groups)) != len(table):
        raise AssertionError("Participant table must have exactly one row per unique participant.")

    cohort_summary = {
        "n_total_participants_in_raw": int(df["subject#"].nunique()),
        "n_included_participants": int(len(table)),
        "n_excluded_participants": int(len(exclusions)),
        "included_participant_ids": [int(s) for s in groups.tolist()],
        "exclusions": exclusions,
        "predictor_columns": predictor_cols,
        "n_predictors": len(predictor_cols),
        "followup_separation_days": {
            "min": float(table["followup_separation_days"].min()),
            "median": float(table["followup_separation_days"].median()),
            "max": float(table["followup_separation_days"].max()),
        },
        "target_delta_motor_updrs": {
            "mean": float(y.mean()),
            "std": float(y.std(ddof=1)),
            "min": float(y.min()),
            "q25": float(y.quantile(0.25)),
            "median": float(y.median()),
            "q75": float(y.quantile(0.75)),
            "max": float(y.max()),
        },
    }
    return table, X, y, groups, cohort_summary


def participant_cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstraps: int = 2000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Compute non-parametric percentile confidence intervals by resampling WHOLE
    participants (clusters) with replacement, never individual rows.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    groups_arr = np.asarray(groups)

    point = float(metric_fn(y_true_arr, y_pred_arr))
    unique_groups = np.unique(groups_arr)
    group_indices = [np.flatnonzero(groups_arr == g) for g in unique_groups]
    n_groups = len(unique_groups)

    rng = np.random.default_rng(random_state)
    scores: List[float] = []
    for _ in range(n_bootstraps):
        sampled_group_pos = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[pos] for pos in sampled_group_pos])
        try:
            val = float(metric_fn(y_true_arr[idx], y_pred_arr[idx]))
            if np.isfinite(val):
                scores.append(val)
        except Exception:
            continue

    if len(scores) < 10:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan")}

    low = float(np.percentile(scores, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0)))
    return {"point": point, "ci_low": low, "ci_high": high}


def paired_participant_bootstrap_diff(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_baseline: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstraps: int = 2000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Paired participant-level bootstrap CI for (metric(model) - metric(baseline)).
    Negative values for MAE/RMSE indicate improvement over the baseline.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    pred_m = np.asarray(y_pred_model, dtype=float)
    pred_b = np.asarray(y_pred_baseline, dtype=float)
    groups_arr = np.asarray(groups)

    point_diff = float(metric_fn(y_true_arr, pred_m) - metric_fn(y_true_arr, pred_b))
    unique_groups = np.unique(groups_arr)
    group_indices = [np.flatnonzero(groups_arr == g) for g in unique_groups]
    n_groups = len(unique_groups)

    rng = np.random.default_rng(random_state)
    diffs: List[float] = []
    for _ in range(n_bootstraps):
        sampled_group_pos = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[pos] for pos in sampled_group_pos])
        try:
            d = float(metric_fn(y_true_arr[idx], pred_m[idx]) - metric_fn(y_true_arr[idx], pred_b[idx]))
            if np.isfinite(d):
                diffs.append(d)
        except Exception:
            continue

    if len(diffs) < 10:
        return {"diff": point_diff, "ci_low": float("nan"), "ci_high": float("nan")}

    return {
        "diff": point_diff,
        "ci_low": float(np.percentile(diffs, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0))),
    }


def _build_stage_b_models(random_state: int) -> Dict[str, Dict[str, Any]]:
    """
    Define the Stage B model suite per docs/PARKINSONS_DATA_TRAINING_PLAN.md:
    1. No-skill baselines (mean and median)
    2. Primary regularized linear models (RidgeCV, ElasticNetCV) with inner CV tuning
    3. Secondary learning comparison (shallow regularized RandomForestRegressor)
    """
    ridge_alphas = np.logspace(-3, 4, 29)
    return {
        "dummy_mean": {
            "role": "no_skill_baseline",
            "estimator": DummyRegressor(strategy="mean"),
            "description": "Predicts training-fold mean delta_motor_UPDRS.",
        },
        "dummy_median": {
            "role": "no_skill_baseline",
            "estimator": DummyRegressor(strategy="median"),
            "description": "Predicts training-fold median delta_motor_UPDRS.",
        },
        "ridge_cv": {
            "role": "primary_regularized_linear",
            "estimator": RidgeCV(alphas=ridge_alphas, scoring="neg_mean_absolute_error"),
            "description": "L2-regularized linear regression with inner LOOCV alpha selection inside each fold.",
        },
        "elastic_net_cv": {
            "role": "primary_regularized_linear",
            "estimator": ElasticNetCV(
                l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
                cv=5,
                random_state=random_state,
                max_iter=10000,
            ),
            "description": "L1/L2 regularized linear regression with inner 5-fold CV strictly inside each training fold.",
        },
        "random_forest_secondary": {
            "role": "secondary_tree_comparison",
            "estimator": RandomForestRegressor(
                n_estimators=200,
                max_depth=3,
                min_samples_leaf=3,
                random_state=random_state,
            ),
            "description": "Secondary tree-ensemble comparison (shallow depth-3 trees for n=42 learning only).",
        },
    }


def _make_fold_pipeline(estimator: Any) -> Pipeline:
    """Fresh fold-encapsulated pipeline fitting imputation, scaling, and estimator on train split only."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", clone(estimator)),
        ]
    )


def run_telemonitoring_stage_b(
    config: TelemonitoringProtocolConfig,
    verify_hash: bool = True,
) -> Dict[str, Any]:
    """
    Execute Stage B & Stage E for UCI 189 Parkinson's Telemonitoring.

    All preprocessing, imputation, scaling, and inner hyperparameter selection are
    fitted strictly inside each outer participant-level training fold.
    """
    data_path = Path(config.data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Telemonitoring CSV not found: {data_path}")

    actual_sha256 = compute_file_sha256(data_path)
    if verify_hash and config.expected_sha256 and actual_sha256 != config.expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {data_path}: expected {config.expected_sha256}, got {actual_sha256}"
        )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_path)
    table, X, y, groups, cohort_summary = build_participant_progression_table(raw_df, config)

    # Deterministic whole-participant splits (table is 1 row per unique participant)
    n_participants = len(table)
    effective_folds = min(config.n_folds, n_participants)
    kf = KFold(n_splits=effective_folds, shuffle=True, random_state=config.random_state)
    splits = list(kf.split(X, y))

    fold_assignments: Dict[str, List[int]] = {}
    fold_id_per_row = np.full(n_participants, -1, dtype=int)
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_subjects = set(groups[train_idx].tolist())
        val_subjects = set(groups[val_idx].tolist())
        if train_subjects.intersection(val_subjects):
            raise AssertionError(f"Participant leakage detected in fold {fold_idx}")
        fold_assignments[f"fold_{fold_idx}"] = sorted(val_subjects)
        fold_id_per_row[val_idx] = fold_idx

    if (fold_id_per_row < 0).any():
        raise AssertionError("Some participants were not assigned to any validation fold.")

    tracker: Optional[LocalExperimentTracker] = None
    run_id: Optional[str] = None
    if config.track_experiments:
        tracker = LocalExperimentTracker(
            db_path=out_dir / "experiments.db",
            experiment_name=config.experiment_name,
        )
        run_id = tracker.start_run(
            run_name=f"{config.study_name}_k{effective_folds}_seed{config.random_state}",
            params=config.model_dump(),
            tags={
                "stage": "B",
                "dataset": "uci_189_telemonitoring",
                "doi": config.doi,
                "research_only": True,
            },
            dataset_sha256=actual_sha256,
            output_dir=out_dir,
        )

    model_specs = _build_stage_b_models(config.random_state)
    oof_predictions: Dict[str, np.ndarray] = {}
    model_results: Dict[str, Any] = {}
    per_fold_rows: List[Dict[str, Any]] = []

    y_arr = y.to_numpy(dtype=float)

    try:
        for model_name, spec in model_specs.items():
            oof_pred = np.zeros(n_participants, dtype=float)
            fold_metrics: List[Dict[str, Any]] = []
            selected_hyperparams: List[Dict[str, Any]] = []

            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                pipe = _make_fold_pipeline(spec["estimator"])
                pipe.fit(X.iloc[train_idx], y_arr[train_idx])
                preds = pipe.predict(X.iloc[val_idx])
                oof_pred[val_idx] = preds

                fold_mae = float(mean_absolute_error(y_arr[val_idx], preds))
                fold_rmse = float(root_mean_squared_error(y_arr[val_idx], preds))
                fold_r2 = float(r2_score(y_arr[val_idx], preds)) if len(val_idx) >= 2 else float("nan")
                fold_metrics.append({
                    "fold": fold_idx,
                    "n_val_participants": int(len(val_idx)),
                    "mae": fold_mae,
                    "rmse": fold_rmse,
                    "r2": fold_r2,
                })

                reg = pipe.named_steps["regressor"]
                hp: Dict[str, Any] = {"fold": fold_idx}
                if hasattr(reg, "alpha_"):
                    hp["alpha_"] = float(reg.alpha_)
                if hasattr(reg, "l1_ratio_"):
                    hp["l1_ratio_"] = float(reg.l1_ratio_)
                selected_hyperparams.append(hp)

                for local_i, row_i in enumerate(val_idx):
                    per_fold_rows.append({
                        "model": model_name,
                        "role": spec["role"],
                        "fold": fold_idx,
                        "subject#": int(groups[row_i]),
                        "y_true_delta_motor_UPDRS": float(y_arr[row_i]),
                        "y_pred_delta_motor_UPDRS": float(preds[local_i]),
                        "residual": float(preds[local_i] - y_arr[row_i]),
                    })

            oof_predictions[model_name] = oof_pred
            mae_ci = participant_cluster_bootstrap_ci(
                y_arr, oof_pred, groups, mean_absolute_error,
                n_bootstraps=config.n_bootstraps, alpha=config.alpha, random_state=config.random_state,
            )
            rmse_ci = participant_cluster_bootstrap_ci(
                y_arr, oof_pred, groups, root_mean_squared_error,
                n_bootstraps=config.n_bootstraps, alpha=config.alpha, random_state=config.random_state + 1,
            )
            r2_ci = participant_cluster_bootstrap_ci(
                y_arr, oof_pred, groups, r2_score,
                n_bootstraps=config.n_bootstraps, alpha=config.alpha, random_state=config.random_state + 2,
            )

            model_results[model_name] = {
                "role": spec["role"],
                "description": spec["description"],
                "oof_mae": mae_ci,
                "oof_rmse": rmse_ci,
                "oof_r2_secondary": r2_ci,
                "fold_metrics": fold_metrics,
                "fold_mae_mean": float(np.mean([f["mae"] for f in fold_metrics])),
                "fold_mae_std": float(np.std([f["mae"] for f in fold_metrics])),
                "fold_rmse_mean": float(np.mean([f["rmse"] for f in fold_metrics])),
                "fold_rmse_std": float(np.std([f["rmse"] for f in fold_metrics])),
                "inner_cv_selected_params": selected_hyperparams,
            }

            if tracker and run_id:
                tracker.log_metrics(
                    {
                        f"{model_name}_oof_mae": mae_ci["point"],
                        f"{model_name}_oof_rmse": rmse_ci["point"],
                        f"{model_name}_oof_r2": r2_ci["point"],
                    },
                    run_id=run_id,
                )

        # Paired participant-level bootstrap comparison against dummy_mean
        baseline_pred = oof_predictions["dummy_mean"]
        for model_name, res in model_results.items():
            if model_name == "dummy_mean":
                continue
            res["vs_dummy_mean_paired_bootstrap"] = {
                "mae_diff": paired_participant_bootstrap_diff(
                    y_arr, oof_predictions[model_name], baseline_pred, groups, mean_absolute_error,
                    n_bootstraps=config.n_bootstraps, alpha=config.alpha, random_state=config.random_state + 10,
                ),
                "rmse_diff": paired_participant_bootstrap_diff(
                    y_arr, oof_predictions[model_name], baseline_pred, groups, root_mean_squared_error,
                    n_bootstraps=config.n_bootstraps, alpha=config.alpha, random_state=config.random_state + 11,
                ),
            }

        # Persist Stage E local reproducible artefacts (all under git-ignored output_dir)
        protocol_path = out_dir / "frozen_protocol.json"
        protocol_path.write_text(json.dumps(config.model_dump(), indent=2), encoding="utf-8")

        preds_path = out_dir / "per_fold_predictions.csv"
        pd.DataFrame(per_fold_rows).to_csv(preds_path, index=False)

        summary = {
            "stage": "B_safe_modeling_workflow_telemonitoring",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "intended_use": config.intended_use,
            "research_question": config.research_question,
            "small_cohort_caveat": (
                f"Cohort contains only {n_participants} participants. Results support "
                "methodological learning about leakage-safe validation only and do not "
                "estimate population-level or clinical performance."
            ),
            "cohort_summary": cohort_summary,
            "metric_definitions": {
                "mae": "Mean Absolute Error on out-of-fold participant delta_motor_UPDRS (lower is better; primary).",
                "rmse": "Root Mean Squared Error on out-of-fold participant delta_motor_UPDRS (lower is better; primary).",
                "r2_secondary": "Coefficient of determination R^2 on out-of-fold predictions (secondary descriptive metric).",
                "uncertainty": (
                    f"{int((1 - config.alpha) * 100)}% non-parametric percentile CIs via "
                    f"{config.n_bootstraps} participant-level cluster bootstrap resamples."
                ),
            },
            "models": model_results,
        }
        summary_path = out_dir / "stage_b_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        manifest = {
            "manifest_version": "1.0.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline_name": "uci_parkinsons_telemonitoring_stage_b",
            "experiment_run_id": run_id,
            "git": _get_git_status(),
            "runtime_environment": _get_runtime_environment(),
            "dataset": {
                "name": config.dataset_name,
                "local_path": str(data_path),
                "source_url": config.source_url,
                "doi": config.doi,
                "license": config.license,
                "attribution": config.attribution,
                "file_size_bytes": data_path.stat().st_size,
                "sha256": actual_sha256,
                "hash_verified": bool(config.expected_sha256 is None or actual_sha256 == config.expected_sha256),
            },
            "frozen_protocol": config.model_dump(),
            "cohort": {
                "n_total_participants": cohort_summary["n_total_participants_in_raw"],
                "n_included_participants": cohort_summary["n_included_participants"],
                "n_excluded_participants": cohort_summary["n_excluded_participants"],
                "exclusions": cohort_summary["exclusions"],
                "n_predictors": cohort_summary["n_predictors"],
                "predictor_columns": cohort_summary["predictor_columns"],
            },
            "validation": {
                "scheme": f"{effective_folds}-fold whole-participant CV (1 row per participant)",
                "random_state": config.random_state,
                "fold_assignments_by_subject": fold_assignments,
                "leakage_controls": [
                    "1 row per participant; predictors strictly restricted to index window [-5, 30] days",
                    "motor_UPDRS, total_UPDRS, test_time, recording counts, and all post-index rows excluded from X",
                    "SimpleImputer, StandardScaler, and inner-CV hyperparameter tuning fit strictly inside each outer training fold",
                    "Whole-participant cluster bootstrap for 95% CIs and paired baseline differences",
                ],
            },
            "local_artifacts": {
                "frozen_protocol.json": compute_file_sha256(protocol_path),
                "stage_b_summary.json": compute_file_sha256(summary_path),
                "per_fold_predictions.csv": compute_file_sha256(preds_path),
            },
            "governance": {
                "intended_use": config.intended_use,
                "clinical_clearance": "None — research and learning exercise only.",
                "data_privacy_note": (
                    "Raw UCI files and row/participant-level predictions remain strictly in "
                    "git-ignored local directories (data/, results/)."
                ),
            },
        }
        manifest_path = out_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if tracker and run_id:
            tracker.log_artifact("frozen_protocol", protocol_path, run_id=run_id)
            tracker.log_artifact("stage_b_summary", summary_path, run_id=run_id)
            tracker.log_artifact("run_manifest", manifest_path, run_id=run_id)
            tracker.end_run(status="COMPLETED", run_id=run_id)

        return {"summary": summary, "manifest": manifest, "output_dir": str(out_dir)}

    except Exception:
        if tracker and run_id:
            tracker.end_run(status="FAILED", run_id=run_id)
        raise
