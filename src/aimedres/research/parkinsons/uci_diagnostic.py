"""
Leakage-Safe UCI 174 Parkinson's Diagnostic Classification Pipeline (Stages C & E).

Implements Stage C of docs/PARKINSONS_DATA_TRAINING_PLAN.md:
- Separate voice-based diagnostic classification exercise (NOT progression prediction
  and NOT external validation of the UCI 189 Telemonitoring model).
- Resolves the 31-vs-32 subject discrepancy against Little et al. (2009, PMC3051371)
  Table 1: primary cohort runs on the 31 Table-1-verified subjects (excluding S31,
  189 rows); sensitivity cohort runs on all 32 Sxx tokens (195 rows).
- Strictly groups all repeated recordings per subject via StratifiedGroupKFold so
  zero recordings from the same participant cross train/validation boundaries.
- Performs imputation, scaling, and inner group-CV regularization tuning strictly
  inside each outer training fold.
- Compares a no-skill prior baseline with a simple L2-regularized logistic regression,
  reporting recording-level and participant-aggregated AUROC, AUPRC, Brier score, and
  balanced accuracy with whole-participant cluster bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field, model_validator
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..tracking import LocalExperimentTracker
from .manifest import compute_file_sha256
from .uci_telemonitoring import (
    UCI_174_TABLE1_HEALTHY_TOKENS,
    UCI_174_TABLE1_PD_TOKENS,
    _get_git_status,
    _get_runtime_environment,
)

logger = logging.getLogger(__name__)

UCI_174_TABLE1_VERIFIED_TOKENS = frozenset(
    set(UCI_174_TABLE1_PD_TOKENS) | set(UCI_174_TABLE1_HEALTHY_TOKENS)
)


class DiagnosticProtocolConfig(BaseModel):
    """Frozen protocol configuration for UCI 174 Parkinson's diagnostic classification."""

    study_name: str = Field(default="uci-parkinsons-diagnostic-stage-c")
    intended_use: str = Field(
        default=(
            "Research and methodological learning exercise only; separate participant-level "
            "voice diagnostic classification, not progression prediction and not clinical validation."
        )
    )
    research_question: str = Field(
        default=(
            "Can sustained-vowel acoustic features discriminate participants with Parkinson's "
            "disease from healthy controls when all repeated recordings per subject are held out together?"
        )
    )

    data_path: str = Field(default="data/real_world/parkinsons_diagnostic.csv")
    dataset_name: str = Field(default="Parkinsons / Oxford voice detection (UCI 174)")
    source_url: str = Field(default="https://archive.ics.uci.edu/dataset/174/parkinsons")
    doi: str = Field(default="10.24432/C59C74")
    license: str = Field(default="CC BY 4.0")
    attribution: str = Field(
        default=(
            "Little MA, McSharry PE, Hunter EJ, Spielman J, Ramig LO (2009), "
            "IEEE Transactions on Biomedical Engineering, 56(4):1015-1022."
        )
    )
    expected_sha256: Optional[str] = Field(
        default="a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5"
    )

    subject_key_regex: str = Field(default=r"(S\d+)")
    n_folds: int = Field(default=4, ge=2, le=8)
    inner_cv_folds: int = Field(default=3, ge=2, le=5)
    regularization_c_grid: List[float] = Field(
        default_factory=lambda: [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    )
    random_state: int = Field(default=42, ge=0)
    n_bootstraps: int = Field(default=2000, ge=100)
    alpha: float = Field(default=0.05, gt=0.0, le=0.5)

    output_dir: str = Field(default="results/uci_parkinsons_diagnostic_stage_c")
    track_experiments: bool = Field(default=True)
    experiment_name: str = Field(default="uci_parkinsons_diagnostic_stage_c")

    @model_validator(mode="after")
    def _validate_scope(self) -> "DiagnosticProtocolConfig":
        if "research" not in self.intended_use.lower():
            raise ValueError("intended_use must explicitly declare research-only scope")
        if not self.regularization_c_grid or any(c <= 0 for c in self.regularization_c_grid):
            raise ValueError("regularization_c_grid must contain strictly positive floats")
        return self

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "DiagnosticProtocolConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {yaml_path}")
        study = raw.get("study", {})
        dataset = raw.get("dataset", {})
        protocol = raw.get("protocol", {})
        validation = raw.get("validation", {})
        output = raw.get("output", {})
        return cls(
            study_name=study.get("name", "uci-parkinsons-diagnostic-stage-c"),
            intended_use=study.get("intended_use", ""),
            research_question=study.get("research_question", ""),
            data_path=dataset.get("local_path", "data/real_world/parkinsons_diagnostic.csv"),
            dataset_name=dataset.get("name", "Parkinsons / Oxford voice detection (UCI 174)"),
            source_url=dataset.get("source_url", ""),
            doi=dataset.get("doi", "10.24432/C59C74"),
            license=dataset.get("license", "CC BY 4.0"),
            attribution=dataset.get("attribution", ""),
            expected_sha256=dataset.get("expected_sha256"),
            subject_key_regex=protocol.get("subject_key_regex", r"(S\d+)"),
            n_folds=int(validation.get("n_folds", 4)),
            inner_cv_folds=int(validation.get("inner_cv_folds", 3)),
            regularization_c_grid=[float(c) for c in validation.get("regularization_c_grid", [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0])],
            random_state=int(validation.get("random_state", 42)),
            n_bootstraps=int(validation.get("n_bootstraps", 2000)),
            alpha=float(validation.get("alpha", 0.05)),
            output_dir=output.get("directory", "results/uci_parkinsons_diagnostic_stage_c"),
            track_experiments=bool(output.get("track_experiments", True)),
            experiment_name=output.get("experiment_name", "uci_parkinsons_diagnostic_stage_c"),
        )


def parse_diagnostic_subjects(
    df: pd.DataFrame,
    subject_key_regex: str = r"(S\d+)",
    exclude_unverified_tokens: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Extract verified participant keys (Sxx) from UCI 174 'name' column and separate
    acoustic predictors from identifiers and labels.
    """
    if "name" not in df.columns or "status" not in df.columns:
        raise ValueError("UCI 174 dataframe must contain 'name' and 'status' columns.")

    work = df.copy()
    extracted = work["name"].astype(str).str.extract(subject_key_regex)[0]
    if extracted.isna().any():
        bad = work.loc[extracted.isna(), "name"].tolist()[:5]
        raise ValueError(f"Could not extract subject key using {subject_key_regex} for rows: {bad}")
    work["subject_key"] = extracted

    # Verify each subject_key has a unique consistent diagnosis label
    label_consistency = work.groupby("subject_key")["status"].nunique()
    inconsistent = label_consistency[label_consistency > 1].index.tolist()
    if inconsistent:
        raise ValueError(f"Inconsistent status labels within subject keys: {inconsistent}")

    excluded_tokens: List[str] = []
    if exclude_unverified_tokens:
        mask_verified = work["subject_key"].isin(UCI_174_TABLE1_VERIFIED_TOKENS)
        excluded_tokens = sorted(work.loc[~mask_verified, "subject_key"].unique().tolist())
        work = work.loc[mask_verified].reset_index(drop=True)

    feature_cols = [c for c in work.columns if c not in ("name", "status", "subject_key")]
    if any(c.lower() in ("name", "status", "subject_key") for c in feature_cols):
        raise AssertionError("Leakage guard tripped: identifier or target in diagnostic features.")

    X = work[feature_cols].copy()
    y = work["status"].astype(int).to_numpy()
    groups = work["subject_key"].to_numpy()

    subj_labels = work.groupby("subject_key")["status"].first()
    meta = {
        "n_rows": int(len(work)),
        "n_subjects": int(len(subj_labels)),
        "n_pd_subjects": int((subj_labels == 1).sum()),
        "n_healthy_subjects": int((subj_labels == 0).sum()),
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "excluded_tokens": excluded_tokens,
        "exclude_unverified_tokens": exclude_unverified_tokens,
    }
    return work, X, y, groups, meta


def _binary_cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstraps: int = 2000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict[str, float]:
    """Participant-level cluster bootstrap CI for binary classification metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    g_arr = np.asarray(groups)

    point = float(metric_fn(y_t, y_p))
    unique_g = np.unique(g_arr)
    g_indices = [np.flatnonzero(g_arr == g) for g in unique_g]
    n_g = len(unique_g)

    rng = np.random.default_rng(random_state)
    scores: List[float] = []
    for _ in range(n_bootstraps):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_indices[i] for i in sampled])
        if len(np.unique(y_t[idx])) < 2:
            continue
        try:
            val = float(metric_fn(y_t[idx], y_p[idx]))
            if np.isfinite(val):
                scores.append(val)
        except Exception:
            continue

    if len(scores) < 10:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan")}

    return {
        "point": point,
        "ci_low": float(np.percentile(scores, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0))),
    }


def _paired_binary_cluster_bootstrap_diff(
    y_true: np.ndarray,
    y_prob_model: np.ndarray,
    y_prob_base: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstraps: int = 2000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict[str, float]:
    y_t = np.asarray(y_true, dtype=int)
    p_m = np.asarray(y_prob_model, dtype=float)
    p_b = np.asarray(y_prob_base, dtype=float)
    g_arr = np.asarray(groups)

    point_diff = float(metric_fn(y_t, p_m) - metric_fn(y_t, p_b))
    unique_g = np.unique(g_arr)
    g_indices = [np.flatnonzero(g_arr == g) for g in unique_g]
    n_g = len(unique_g)

    rng = np.random.default_rng(random_state)
    diffs: List[float] = []
    for _ in range(n_bootstraps):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_indices[i] for i in sampled])
        if len(np.unique(y_t[idx])) < 2:
            continue
        try:
            d = float(metric_fn(y_t[idx], p_m[idx]) - metric_fn(y_t[idx], p_b[idx]))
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


def _select_best_logreg_c_group_cv(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    c_grid: List[float],
    inner_folds: int,
    random_state: int,
) -> float:
    """Tune L2 LogisticRegression C strictly via inner participant-grouped CV on Brier score."""
    n_healthy = int(len(np.unique(groups_tr[y_tr == 0])))
    n_pd = int(len(np.unique(groups_tr[y_tr == 1])))
    eff_inner = max(2, min(inner_folds, n_healthy, n_pd))
    inner_cv = StratifiedGroupKFold(n_splits=eff_inner, shuffle=True, random_state=random_state)
    inner_splits = list(inner_cv.split(X_tr, y_tr, groups=groups_tr))

    best_c = c_grid[0]
    best_brier = float("inf")
    for c_val in c_grid:
        oof_p = np.zeros(len(y_tr), dtype=float)
        for tr_i, va_i in inner_splits:
            if set(groups_tr[tr_i]).intersection(set(groups_tr[va_i])):
                raise AssertionError("Inner CV subject leakage detected.")
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_val, max_iter=2000, random_state=random_state)),
            ])
            pipe.fit(X_tr.iloc[tr_i], y_tr[tr_i])
            oof_p[va_i] = pipe.predict_proba(X_tr.iloc[va_i])[:, 1]
        score = float(brier_score_loss(y_tr, oof_p))
        if score < best_brier:
            best_brier = score
            best_c = c_val
    return float(best_c)


def _evaluate_cohort_variant(
    raw_df: pd.DataFrame,
    config: DiagnosticProtocolConfig,
    exclude_unverified_tokens: bool,
    variant_label: str,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Run participant-grouped CV for one cohort variant (primary 31 vs sensitivity 32)."""
    work, X, y, groups, meta = parse_diagnostic_subjects(
        raw_df,
        subject_key_regex=config.subject_key_regex,
        exclude_unverified_tokens=exclude_unverified_tokens,
    )

    n_healthy = meta["n_healthy_subjects"]
    n_pd = meta["n_pd_subjects"]
    eff_folds = min(config.n_folds, n_healthy, n_pd)
    if eff_folds < 2:
        raise ValueError(f"Insufficient subjects per class for grouped CV: healthy={n_healthy}, pd={n_pd}")

    cv = StratifiedGroupKFold(n_splits=eff_folds, shuffle=True, random_state=config.random_state)
    splits = list(cv.split(X, y, groups=groups))

    fold_assignments: Dict[str, List[str]] = {}
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_subj = set(groups[tr_idx].tolist())
        va_subj = set(groups[va_idx].tolist())
        if tr_subj.intersection(va_subj):
            raise AssertionError(f"Subject leakage detected in Stage C fold {fold_idx}")
        fold_assignments[f"fold_{fold_idx}"] = sorted(va_subj)

    model_names = ("dummy_prior", "logistic_regression_l2_cv")
    oof_probs: Dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=float) for m in model_names}
    selected_cs: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        X_tr, y_tr, g_tr = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        X_va, y_va, g_va = X.iloc[va_idx], y[va_idx], groups[va_idx]

        # 1. No-skill prior baseline
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(X_tr, y_tr)
        p_dummy = dummy.predict_proba(X_va)[:, 1]
        oof_probs["dummy_prior"][va_idx] = p_dummy

        # 2. Regularized L2 logistic regression with inner group-CV C selection
        best_c = _select_best_logreg_c_group_cv(
            X_tr, y_tr, g_tr,
            c_grid=config.regularization_c_grid,
            inner_folds=config.inner_cv_folds,
            random_state=config.random_state + fold_idx,
        )
        selected_cs.append({"fold": fold_idx, "selected_C": best_c})
        lr_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=best_c, max_iter=2000, random_state=config.random_state)),
        ])
        lr_pipe.fit(X_tr, y_tr)
        p_lr = lr_pipe.predict_proba(X_va)[:, 1]
        oof_probs["logistic_regression_l2_cv"][va_idx] = p_lr

        for m_name, p_vec in (("dummy_prior", p_dummy), ("logistic_regression_l2_cv", p_lr)):
            for local_i, row_i in enumerate(va_idx):
                pred_rows.append({
                    "variant": variant_label,
                    "model": m_name,
                    "fold": fold_idx,
                    "name": str(work.iloc[row_i]["name"]),
                    "subject_key": str(g_va[local_i]),
                    "y_true": int(y_va[local_i]),
                    "y_prob": float(p_vec[local_i]),
                    "y_pred_0_5": int(p_vec[local_i] >= 0.5),
                })

    def _bacc(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(balanced_accuracy_score(yt, (yp >= 0.5).astype(int)))

    models_summary: Dict[str, Any] = {}
    subj_agg_probs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for m_name in model_names:
        probs = oof_probs[m_name]
        # Participant-aggregated OOF (1 mean probability per unique participant)
        agg_df = (
            pd.DataFrame({"subject_key": groups, "y_true": y, "y_prob": probs})
            .groupby("subject_key", sort=True, as_index=False)
            .agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))
        )
        s_y = agg_df["y_true"].to_numpy(dtype=int)
        s_p = agg_df["y_prob"].to_numpy(dtype=float)
        s_g = agg_df["subject_key"].to_numpy()
        subj_agg_probs[m_name] = (s_y, s_p, s_g)

        models_summary[m_name] = {
            "role": "no_skill_baseline" if m_name == "dummy_prior" else "primary_regularized_linear",
            "recording_level_oof": {
                "auroc": _binary_cluster_bootstrap_ci(y, probs, groups, roc_auc_score, config.n_bootstraps, config.alpha, config.random_state),
                "auprc": _binary_cluster_bootstrap_ci(y, probs, groups, average_precision_score, config.n_bootstraps, config.alpha, config.random_state + 1),
                "brier": _binary_cluster_bootstrap_ci(y, probs, groups, brier_score_loss, config.n_bootstraps, config.alpha, config.random_state + 2),
                "balanced_accuracy": _binary_cluster_bootstrap_ci(y, probs, groups, _bacc, config.n_bootstraps, config.alpha, config.random_state + 3),
            },
            "participant_aggregated_oof": {
                "auroc": _binary_cluster_bootstrap_ci(s_y, s_p, s_g, roc_auc_score, config.n_bootstraps, config.alpha, config.random_state + 4),
                "auprc": _binary_cluster_bootstrap_ci(s_y, s_p, s_g, average_precision_score, config.n_bootstraps, config.alpha, config.random_state + 5),
                "brier": _binary_cluster_bootstrap_ci(s_y, s_p, s_g, brier_score_loss, config.n_bootstraps, config.alpha, config.random_state + 6),
                "balanced_accuracy": _binary_cluster_bootstrap_ci(s_y, s_p, s_g, _bacc, config.n_bootstraps, config.alpha, config.random_state + 7),
            },
        }
        if m_name == "logistic_regression_l2_cv":
            models_summary[m_name]["inner_cv_selected_C"] = selected_cs
            models_summary[m_name]["vs_dummy_prior_recording_level"] = {
                "auroc_diff": _paired_binary_cluster_bootstrap_diff(
                    y, probs, oof_probs["dummy_prior"], groups, roc_auc_score,
                    config.n_bootstraps, config.alpha, config.random_state + 20,
                ),
                "brier_diff": _paired_binary_cluster_bootstrap_diff(
                    y, probs, oof_probs["dummy_prior"], groups, brier_score_loss,
                    config.n_bootstraps, config.alpha, config.random_state + 21,
                ),
            }
            s_y_b, s_p_b, s_g_b = subj_agg_probs["dummy_prior"]
            models_summary[m_name]["vs_dummy_prior_participant_level"] = {
                "auroc_diff": _paired_binary_cluster_bootstrap_diff(
                    s_y, s_p, s_p_b, s_g, roc_auc_score,
                    config.n_bootstraps, config.alpha, config.random_state + 22,
                ),
                "brier_diff": _paired_binary_cluster_bootstrap_diff(
                    s_y, s_p, s_p_b, s_g, brier_score_loss,
                    config.n_bootstraps, config.alpha, config.random_state + 23,
                ),
            }

    variant_summary = {
        "variant": variant_label,
        "cohort": meta,
        "n_folds": eff_folds,
        "fold_assignments_by_subject": fold_assignments,
        "models": models_summary,
    }
    return variant_summary, pd.DataFrame(pred_rows)


def run_diagnostic_stage_c(
    config: DiagnosticProtocolConfig,
    verify_hash: bool = True,
) -> Dict[str, Any]:
    """
    Execute Stage C & Stage E for UCI 174 Parkinson's Diagnostic Voice Study.
    Runs both primary (31 Table-1-verified subjects, excluding S31) and sensitivity
    (all 32 Sxx tokens) analyses with strict participant grouping.
    """
    data_path = Path(config.data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Diagnostic CSV not found: {data_path}")

    actual_sha256 = compute_file_sha256(data_path)
    if verify_hash and config.expected_sha256 and actual_sha256 != config.expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {data_path}: expected {config.expected_sha256}, got {actual_sha256}"
        )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(data_path)

    tracker: Optional[LocalExperimentTracker] = None
    run_id: Optional[str] = None
    if config.track_experiments:
        tracker = LocalExperimentTracker(
            db_path=out_dir / "experiments.db",
            experiment_name=config.experiment_name,
        )
        run_id = tracker.start_run(
            run_name=f"{config.study_name}_k{config.n_folds}_seed{config.random_state}",
            params=config.model_dump(),
            tags={"stage": "C", "dataset": "uci_174_diagnostic", "doi": config.doi, "research_only": True},
            dataset_sha256=actual_sha256,
            output_dir=out_dir,
        )

    try:
        primary_res, primary_preds = _evaluate_cohort_variant(
            raw_df, config, exclude_unverified_tokens=True, variant_label="primary_31_verified_excluding_S31"
        )
        sens_res, sens_preds = _evaluate_cohort_variant(
            raw_df, config, exclude_unverified_tokens=False, variant_label="sensitivity_32_all_tokens"
        )

        protocol_path = out_dir / "frozen_protocol.json"
        protocol_path.write_text(json.dumps(config.model_dump(), indent=2), encoding="utf-8")

        p31_path = out_dir / "per_fold_predictions_primary_31.csv"
        p32_path = out_dir / "per_fold_predictions_sensitivity_32.csv"
        primary_preds.to_csv(p31_path, index=False)
        sens_preds.to_csv(p32_path, index=False)

        summary = {
            "stage": "C_separate_diagnostic_classification_uci_174",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "intended_use": config.intended_use,
            "research_question": config.research_question,
            "separation_disclaimer": (
                "Diagnostic voice classification only. Do NOT treat this task as disease "
                "progression prediction or as external validation of UCI 189 Telemonitoring."
            ),
            "discrepancy_resolution": (
                "Little et al. (2009, PMC3051371) Table 1 lists 31 subjects (23 PD, 8 healthy). "
                "The UCI CSV contains 32 distinct Sxx tokens because S31 (6 rows, status=1) is "
                "absent from Table 1. Both 31-subject (primary) and 32-token (sensitivity) results are reported."
            ),
            "variants": {
                "primary_31_verified": primary_res,
                "sensitivity_32_all_tokens": sens_res,
            },
        }
        summary_path = out_dir / "stage_c_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        manifest = {
            "manifest_version": "1.0.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline_name": "uci_parkinsons_diagnostic_stage_c",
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
            "validation": {
                "scheme": f"{config.n_folds}-fold StratifiedGroupKFold grouped strictly on Sxx subject key",
                "random_state": config.random_state,
                "primary_fold_assignments": primary_res["fold_assignments_by_subject"],
                "sensitivity_fold_assignments": sens_res["fold_assignments_by_subject"],
                "leakage_controls": [
                    "All repeated recordings per Sxx token remain in a single fold",
                    "Imputation, scaling, and inner group-CV C selection fit strictly on outer training folds",
                    "Uncertainty computed via whole-participant cluster bootstrap (2,000 resamples)",
                ],
            },
            "local_artifacts": {
                "frozen_protocol.json": compute_file_sha256(protocol_path),
                "stage_c_summary.json": compute_file_sha256(summary_path),
                "per_fold_predictions_primary_31.csv": compute_file_sha256(p31_path),
                "per_fold_predictions_sensitivity_32.csv": compute_file_sha256(p32_path),
            },
            "governance": {
                "intended_use": config.intended_use,
                "clinical_clearance": "None — research and learning exercise only.",
            },
        }
        manifest_path = out_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if tracker and run_id:
            lr_p = primary_res["models"]["logistic_regression_l2_cv"]
            tracker.log_metrics(
                {
                    "primary31_lr_rec_auroc": lr_p["recording_level_oof"]["auroc"]["point"],
                    "primary31_lr_rec_auprc": lr_p["recording_level_oof"]["auprc"]["point"],
                    "primary31_lr_rec_brier": lr_p["recording_level_oof"]["brier"]["point"],
                    "primary31_lr_subj_auroc": lr_p["participant_aggregated_oof"]["auroc"]["point"],
                    "primary31_lr_subj_brier": lr_p["participant_aggregated_oof"]["brier"]["point"],
                },
                run_id=run_id,
            )
            tracker.log_artifact("stage_c_summary", summary_path, run_id=run_id)
            tracker.log_artifact("run_manifest", manifest_path, run_id=run_id)
            tracker.end_run(status="COMPLETED", run_id=run_id)

        return {"summary": summary, "manifest": manifest, "output_dir": str(out_dir)}

    except Exception:
        if tracker and run_id:
            tracker.end_run(status="FAILED", run_id=run_id)
        raise
