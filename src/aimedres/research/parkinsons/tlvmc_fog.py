"""
Leakage-Safe Kaggle TLVMC Parkinson's Freezing of Gait Pipeline (Large-Cohort Scale-Up).

Scales the Daphnet Stage D wearable-sensor workflow to the much larger TLVMC cohort
(lab tDCS-FOG at 128 Hz in m/s^2 + home/daily-living DeFOG at 100 Hz in g):
- Harmonizes physical units to g (divides tDCS-FOG by 9.80665 m/s^2) and extracts
  fixed-duration windows (4.0 s / 2.0 s step) using each cohort's exact sampling rate.
- Enforces `Valid == 1` and `Task == 1` contiguous segmentation for DeFOG so windows
  never cross invalid/unannotated gaps or recording boundaries.
- Splits strictly by `Subject` BEFORE windowing (zero participant overlap across folds,
  including when a participant spans multiple visits or cohorts).
- Evaluates BOTH:
  1. Pooled 5-fold whole-participant CV (binary any-FoG AUPRC/AUROC/Brier/F1 + 3-class
     subtype mAP across StartHesitation, Turn, Walking) with whole-participant cluster
     bootstrap 95% CIs.
  2. Cross-domain transfer (`tdcsfog` lab -> `defog` home and `defog` home -> `tdcsfog`
     lab), strictly excluding any shared Subject IDs between train and test domains.
- Records full Stage E provenance manifest, fold assignments, per-fold predictions
  (local/git-ignored), and LocalExperimentTracker lineage.

Research and methodological learning use ONLY — not clinical validation.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field, model_validator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..tracking import LocalExperimentTracker
from .manifest import compute_file_sha256
from .uci_diagnostic import (
    _binary_cluster_bootstrap_ci,
    _paired_binary_cluster_bootstrap_diff,
)
from .uci_telemonitoring import _get_git_status, _get_runtime_environment

logger = logging.getLogger(__name__)

STANDARD_GRAVITY_M_S2 = 9.80665
TLVMC_ACCEL_COLS: Tuple[str, ...] = ("AccV", "AccML", "AccAP")
TLVMC_EVENT_COLS: Tuple[str, ...] = ("StartHesitation", "Turn", "Walking")


@dataclass(frozen=True)
class TLVMCRecordingRef:
    """Metadata pointer to a single TLVMC recording CSV (lazy-loaded per fold to bound RAM)."""

    cohort: str  # "tdcsfog" or "defog"
    recording_id: str
    subject_id: str
    csv_path: Path
    sampling_rate_hz: float
    convert_to_g_divisor: float
    require_valid_task_mask: bool
    visit: Optional[str] = None
    medication: Optional[str] = None


class TLVMCProtocolConfig(BaseModel):
    """Frozen protocol configuration for Kaggle TLVMC Freezing of Gait study."""

    study_name: str = Field(default="tlvmc-parkinsons-fog-scaleup")
    intended_use: str = Field(
        default=(
            "Research and methodological learning exercise only; large-cohort wearable "
            "accelerometer freezing-of-gait detection, not clinical validation."
        )
    )
    research_question: str = Field(
        default=(
            "Do lower-back 3-axis accelerometer features generalize across unseen "
            "participants and across lab (tDCS-FOG) vs home (DeFOG) domains?"
        )
    )

    data_dir: str = Field(default="data/real_world/tlvmc_fog")
    source_url: str = Field(
        default="https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction"
    )
    license_note: str = Field(
        default=(
            "Subject to Kaggle competition rules (allows individual research use; "
            "prohibits redistribution). Keep strictly local and git-ignored."
        )
    )

    tdcsfog_sampling_rate_hz: float = Field(default=128.0, gt=0.0)
    tdcsfog_g_divisor: float = Field(default=STANDARD_GRAVITY_M_S2, gt=0.0)
    defog_sampling_rate_hz: float = Field(default=100.0, gt=0.0)
    defog_g_divisor: float = Field(default=1.0, gt=0.0)

    window_seconds: float = Field(default=4.0, gt=0.25)
    step_seconds: float = Field(default=2.0, gt=0.1)
    freeze_fraction_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    locomotor_band_hz: Tuple[float, float] = Field(default=(0.5, 3.0))
    freeze_band_hz: Tuple[float, float] = Field(default=(3.0, 8.0))
    highfreq_band_hz: Tuple[float, float] = Field(default=(8.0, 15.0))
    run_cross_domain_transfer: bool = Field(default=True)
    max_files_per_cohort: Optional[int] = Field(default=None, ge=1)

    n_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = Field(default=42, ge=0)
    n_bootstraps: int = Field(default=1000, ge=100)
    alpha: float = Field(default=0.05, gt=0.0, le=0.5)

    output_dir: str = Field(default="results/tlvmc_parkinsons_fog")
    track_experiments: bool = Field(default=True)
    experiment_name: str = Field(default="tlvmc_parkinsons_fog")

    @model_validator(mode="after")
    def _validate(self) -> "TLVMCProtocolConfig":
        if "research" not in self.intended_use.lower():
            raise ValueError("intended_use must explicitly declare research-only scope")
        if self.step_seconds > self.window_seconds:
            raise ValueError("step_seconds must be <= window_seconds")
        for name, band in (
            ("locomotor_band_hz", self.locomotor_band_hz),
            ("freeze_band_hz", self.freeze_band_hz),
            ("highfreq_band_hz", self.highfreq_band_hz),
        ):
            if band[0] >= band[1]:
                raise ValueError(f"{name} must be an increasing (low, high) pair")
        return self

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "TLVMCProtocolConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {yaml_path}")
        study = raw.get("study", {})
        dataset = raw.get("dataset", {})
        cohorts = dataset.get("cohorts", {})
        tdcs = cohorts.get("tdcsfog", {})
        defog = cohorts.get("defog", {})
        protocol = raw.get("protocol", {})
        validation = raw.get("validation", {})
        output = raw.get("output", {})
        return cls(
            study_name=study.get("name", "tlvmc-parkinsons-fog-scaleup"),
            intended_use=study.get("intended_use", ""),
            research_question=study.get("research_question", ""),
            data_dir=dataset.get("local_dir", "data/real_world/tlvmc_fog"),
            source_url=dataset.get("source_url", ""),
            license_note=dataset.get("license_note", ""),
            tdcsfog_sampling_rate_hz=float(tdcs.get("sampling_rate_hz", 128.0)),
            tdcsfog_g_divisor=float(tdcs.get("convert_to_g_divisor", STANDARD_GRAVITY_M_S2)),
            defog_sampling_rate_hz=float(defog.get("sampling_rate_hz", 100.0)),
            defog_g_divisor=float(defog.get("convert_to_g_divisor", 1.0)),
            window_seconds=float(protocol.get("window_seconds", 4.0)),
            step_seconds=float(protocol.get("step_seconds", 2.0)),
            freeze_fraction_threshold=float(protocol.get("freeze_fraction_threshold", 0.5)),
            locomotor_band_hz=tuple(float(x) for x in protocol.get("locomotor_band_hz", [0.5, 3.0])),  # type: ignore[arg-type]
            freeze_band_hz=tuple(float(x) for x in protocol.get("freeze_band_hz", [3.0, 8.0])),  # type: ignore[arg-type]
            highfreq_band_hz=tuple(float(x) for x in protocol.get("highfreq_band_hz", [8.0, 15.0])),  # type: ignore[arg-type]
            run_cross_domain_transfer=bool(protocol.get("run_cross_domain_transfer", True)),
            max_files_per_cohort=protocol.get("max_files_per_cohort"),
            n_folds=int(validation.get("n_folds", 5)),
            random_state=int(validation.get("random_state", 42)),
            n_bootstraps=int(validation.get("n_bootstraps", 1000)),
            alpha=float(validation.get("alpha", 0.05)),
            output_dir=output.get("directory", "results/tlvmc_parkinsons_fog"),
            track_experiments=bool(output.get("track_experiments", True)),
            experiment_name=output.get("experiment_name", "tlvmc_parkinsons_fog"),
        )


def tlvmc_feature_names() -> List[str]:
    """Ordered names of the 33 cohort-invariant lower-back accelerometer window features."""
    names: List[str] = []
    for ch in ("AccV", "AccML", "AccAP", "AccMag"):
        names.extend([
            f"{ch}_mean",
            f"{ch}_std",
            f"{ch}_rms_ac",
            f"{ch}_iqr",
            f"{ch}_locomotor_power",
            f"{ch}_freeze_power",
            f"{ch}_freeze_index",
        ])
    names.extend([
        "corr_AccV_AccML",
        "corr_AccV_AccAP",
        "corr_AccML_AccAP",
        "AccMag_highfreq_power",
        "AccMag_total_ac_power",
    ])
    return names


def discover_tlvmc_recordings(
    data_dir: Union[str, Path],
    config: TLVMCProtocolConfig,
) -> Tuple[List[TLVMCRecordingRef], Dict[str, Any]]:
    """
    Discover local TLVMC `tdcsfog` and `defog` training recordings joined with their
    metadata CSVs (`tdcsfog_metadata.csv`, `defog_metadata.csv`).
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"TLVMC dataset directory not found: {root}. "
            "Accept the Kaggle competition rules in your own account and extract "
            "tlvmc-parkinsons-freezing-gait-prediction.zip into data/real_world/tlvmc_fog/."
        )

    cohort_specs = [
        (
            "tdcsfog",
            root / "tdcsfog_metadata.csv",
            root / "train" / "tdcsfog",
            config.tdcsfog_sampling_rate_hz,
            config.tdcsfog_g_divisor,
            False,
        ),
        (
            "defog",
            root / "defog_metadata.csv",
            root / "train" / "defog",
            config.defog_sampling_rate_hz,
            config.defog_g_divisor,
            True,
        ),
    ]

    refs: List[TLVMCRecordingRef] = []
    audit: Dict[str, Any] = {
        "data_dir": str(root),
        "cohorts": {},
        "metadata_sha256": {},
    }

    subjects_csv = root / "subjects.csv"
    if subjects_csv.is_file():
        audit["metadata_sha256"]["subjects.csv"] = compute_file_sha256(subjects_csv)

    for cohort, meta_path, train_dir, fs_hz, g_div, req_valid in cohort_specs:
        if not meta_path.is_file() or not train_dir.is_dir():
            audit["cohorts"][cohort] = {"present": False}
            continue

        audit["metadata_sha256"][meta_path.name] = compute_file_sha256(meta_path)
        meta = pd.read_csv(meta_path)
        if not {"Id", "Subject"}.issubset(meta.columns):
            raise ValueError(f"{meta_path.name} missing required columns 'Id' and 'Subject'")

        cohort_refs: List[TLVMCRecordingRef] = []
        missing_files = 0
        for row in meta.sort_values("Id").itertuples(index=False):
            rec_id = str(getattr(row, "Id"))
            subj_id = str(getattr(row, "Subject"))
            csv_path = train_dir / f"{rec_id}.csv"
            if not csv_path.is_file():
                missing_files += 1
                continue
            visit = str(getattr(row, "Visit")) if hasattr(row, "Visit") else None
            med = str(getattr(row, "Medication")) if hasattr(row, "Medication") else None
            cohort_refs.append(
                TLVMCRecordingRef(
                    cohort=cohort,
                    recording_id=rec_id,
                    subject_id=subj_id,
                    csv_path=csv_path,
                    sampling_rate_hz=fs_hz,
                    convert_to_g_divisor=g_div,
                    require_valid_task_mask=req_valid,
                    visit=visit,
                    medication=med,
                )
            )
            if config.max_files_per_cohort and len(cohort_refs) >= config.max_files_per_cohort:
                break

        refs.extend(cohort_refs)
        audit["cohorts"][cohort] = {
            "present": True,
            "n_recordings_found": len(cohort_refs),
            "n_metadata_missing_csv": missing_files,
            "n_unique_subjects": len({r.subject_id for r in cohort_refs}),
            "sampling_rate_hz": fs_hz,
            "convert_to_g_divisor": g_div,
        }

    if not refs:
        raise FileNotFoundError(
            f"No TLVMC train CSVs matched metadata inside {root}. "
            "Expected train/tdcsfog/*.csv + tdcsfog_metadata.csv and/or train/defog/*.csv + defog_metadata.csv."
        )

    all_subjs = sorted({r.subject_id for r in refs})
    tdcs_subjs = {r.subject_id for r in refs if r.cohort == "tdcsfog"}
    defog_subjs = {r.subject_id for r in refs if r.cohort == "defog"}
    audit["n_total_recordings"] = len(refs)
    audit["n_total_unique_subjects"] = len(all_subjs)
    audit["shared_subjects_between_tdcsfog_and_defog"] = sorted(tdcs_subjs.intersection(defog_subjs))

    # Deterministic directory inventory digest (filenames + byte sizes)
    inv = hashlib.sha256()
    for r in sorted(refs, key=lambda x: (x.cohort, x.recording_id)):
        inv.update(f"{r.cohort}/{r.recording_id}:{r.csv_path.stat().st_size}\n".encode("utf-8"))
    audit["inventory_sha256"] = inv.hexdigest()
    return refs, audit


def _safe_pair_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Pearson correlation between (n_w, win) arrays, returning 0 on constant windows."""
    a_c = a - a.mean(axis=1, keepdims=True)
    b_c = b - b.mean(axis=1, keepdims=True)
    num = np.sum(a_c * b_c, axis=1)
    den = np.sqrt(np.sum(a_c ** 2, axis=1) * np.sum(b_c ** 2, axis=1))
    out = np.zeros(a.shape[0], dtype=np.float64)
    valid = den > 1e-12
    out[valid] = num[valid] / den[valid]
    return np.clip(out, -1.0, 1.0)


def compute_tlvmc_window_features(
    acc_w: np.ndarray,
    sampling_rate_hz: float,
    locomotor_band_hz: Tuple[float, float] = (0.5, 3.0),
    freeze_band_hz: Tuple[float, float] = (3.0, 8.0),
    highfreq_band_hz: Tuple[float, float] = (8.0, 15.0),
) -> np.ndarray:
    """
    Compute the 33 cohort-invariant time- and frequency-domain features from a batch
    of harmonized (in g) 3-axis accelerometer windows `acc_w` of shape `(n_w, win, 3)`.
    """
    n_w, win, _ = acc_w.shape
    freqs = np.fft.rfftfreq(win, d=1.0 / sampling_rate_hz)
    loco_mask = (freqs >= locomotor_band_hz[0]) & (freqs <= locomotor_band_hz[1])
    frz_mask = (freqs >= freeze_band_hz[0]) & (freqs <= freeze_band_hz[1])
    hf_mask = (freqs >= highfreq_band_hz[0]) & (freqs <= highfreq_band_hz[1])

    mag_w = np.linalg.norm(acc_w, axis=2, keepdims=True)  # (n_w, win, 1)
    sig4 = np.concatenate([acc_w, mag_w], axis=2)  # (n_w, win, 4)

    mean_f = sig4.mean(axis=1)
    centered = sig4 - mean_f[:, None, :]
    std_f = centered.std(axis=1)
    rms_ac = np.sqrt(np.mean(centered ** 2, axis=1))
    q75, q25 = np.percentile(sig4, [75.0, 25.0], axis=1)
    iqr_f = q75 - q25

    spec = np.abs(np.fft.rfft(centered, axis=1)) ** 2 / float(win)
    loco_p = spec[:, loco_mask, :].mean(axis=1)
    frz_p = spec[:, frz_mask, :].mean(axis=1)
    frz_idx = frz_p / (loco_p + 1e-6)

    base28 = np.stack([mean_f, std_f, rms_ac, iqr_f, loco_p, frz_p, frz_idx], axis=2).reshape(n_w, -1)

    corr_v_ml = _safe_pair_corr(acc_w[:, :, 0], acc_w[:, :, 1])
    corr_v_ap = _safe_pair_corr(acc_w[:, :, 0], acc_w[:, :, 2])
    corr_ml_ap = _safe_pair_corr(acc_w[:, :, 1], acc_w[:, :, 2])
    mag_hf_p = spec[:, hf_mask, 3].mean(axis=1)
    mag_tot_p = spec[:, 1:, 3].mean(axis=1)

    extra5 = np.column_stack([corr_v_ml, corr_v_ap, corr_ml_ap, mag_hf_p, mag_tot_p])
    return np.hstack([base28, extra5]).astype(np.float64, copy=False)


def extract_tlvmc_windows_for_recording(
    ref: TLVMCRecordingRef,
    config: TLVMCProtocolConfig,
    df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Extract cohort-harmonized 4-second windows strictly within valid contiguous segments
    of a single TLVMC recording.

    Returns:
        (X_features [n_w, 33], y_any_fog [n_w], y_subtypes [n_w, 3], meta_df)
    """
    if df is None:
        df = pd.read_csv(ref.csv_path)

    required = set(TLVMC_ACCEL_COLS) | set(TLVMC_EVENT_COLS)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Recording {ref.recording_id} missing required columns: {missing}")

    win = max(16, int(round(config.window_seconds * ref.sampling_rate_hz)))
    step = max(1, int(round(config.step_seconds * ref.sampling_rate_hz)))

    # Harmonize acceleration to g
    accel = df.loc[:, list(TLVMC_ACCEL_COLS)].to_numpy(dtype=np.float64) / float(ref.convert_to_g_divisor)
    events = df.loc[:, list(TLVMC_EVENT_COLS)].to_numpy(dtype=np.int8)
    time_steps = df["Time"].to_numpy(dtype=np.int64) if "Time" in df.columns else np.arange(len(df), dtype=np.int64)

    if ref.require_valid_task_mask:
        if not {"Valid", "Task"}.issubset(df.columns):
            raise ValueError(f"DeFOG recording {ref.recording_id} missing 'Valid' and/or 'Task' columns")
        valid_mask = (df["Valid"].to_numpy() == 1) & (df["Task"].to_numpy() == 1)
    else:
        valid_mask = np.ones(len(df), dtype=bool)

    # Also exclude NaN acceleration rows from contiguous valid segments
    valid_mask &= np.all(np.isfinite(accel), axis=1)

    if not np.any(valid_mask):
        return (
            np.empty((0, len(tlvmc_feature_names())), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            pd.DataFrame(),
        )

    freqs = np.fft.rfftfreq(win, d=1.0 / ref.sampling_rate_hz)
    loco_mask = (freqs >= config.locomotor_band_hz[0]) & (freqs <= config.locomotor_band_hz[1])
    frz_mask = (freqs >= config.freeze_band_hz[0]) & (freqs <= config.freeze_band_hz[1])
    hf_mask = (freqs >= config.highfreq_band_hz[0]) & (freqs <= config.highfreq_band_hz[1])

    padded = np.concatenate(([False], valid_mask, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    X_blocks: List[np.ndarray] = []
    y_any_blocks: List[np.ndarray] = []
    y_sub_blocks: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []

    for seg_start, seg_end in zip(starts, ends):
        if int(seg_end - seg_start) < win:
            continue
        win_starts = np.arange(seg_start, seg_end - win + 1, step, dtype=int)
        n_w = len(win_starts)
        if n_w == 0:
            continue

        offsets = win_starts[:, None] + np.arange(win)[None, :]
        acc_w = accel[offsets]  # (n_w, win, 3)
        feats = compute_tlvmc_window_features(
            acc_w,
            sampling_rate_hz=ref.sampling_rate_hz,
            locomotor_band_hz=config.locomotor_band_hz,
            freeze_band_hz=config.freeze_band_hz,
            highfreq_band_hz=config.highfreq_band_hz,
        )

        ev_w = events[offsets]  # (n_w, win, 3)
        sub_frac = ev_w.mean(axis=1)  # (n_w, 3)
        any_frac = (ev_w.sum(axis=2) > 0).mean(axis=1)  # (n_w,)

        y_sub = (sub_frac >= config.freeze_fraction_threshold).astype(np.int64)
        y_any = (any_frac >= config.freeze_fraction_threshold).astype(np.int64)

        X_blocks.append(feats)
        y_any_blocks.append(y_any)
        y_sub_blocks.append(y_sub)

        t0 = time_steps[win_starts]
        t1 = time_steps[win_starts + win - 1]
        for i in range(n_w):
            meta_rows.append({
                "cohort": ref.cohort,
                "subject_id": ref.subject_id,
                "recording_id": ref.recording_id,
                "window_start_idx": int(win_starts[i]),
                "window_start_step": int(t0[i]),
                "window_end_step": int(t1[i]),
                "any_fog_fraction": float(any_frac[i]),
                "y_any_fog": int(y_any[i]),
                "y_StartHesitation": int(y_sub[i, 0]),
                "y_Turn": int(y_sub[i, 1]),
                "y_Walking": int(y_sub[i, 2]),
            })

    if not X_blocks:
        return (
            np.empty((0, len(tlvmc_feature_names())), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            pd.DataFrame(),
        )

    return (
        np.vstack(X_blocks),
        np.concatenate(y_any_blocks),
        np.vstack(y_sub_blocks),
        pd.DataFrame(meta_rows),
    )


def _extract_windows_for_subjects(
    subjects: Sequence[str],
    refs_by_subject: Dict[str, List[TLVMCRecordingRef]],
    config: TLVMCProtocolConfig,
    in_memory_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Window all recordings belonging strictly to the given participant subset."""
    Xs, y_anys, y_subs, gs, metas = [], [], [], [], []
    for subj in subjects:
        for ref in refs_by_subject.get(subj, []):
            df_opt = in_memory_dfs.get(f"{ref.cohort}/{ref.recording_id}") if in_memory_dfs else None
            X_r, y_r, ys_r, m_r = extract_tlvmc_windows_for_recording(ref, config, df=df_opt)
            if len(y_r) == 0:
                continue
            Xs.append(X_r)
            y_anys.append(y_r)
            y_subs.append(ys_r)
            gs.append(np.full(len(y_r), ref.subject_id, dtype=object))
            metas.append(m_r)

    if not Xs:
        return (
            np.empty((0, len(tlvmc_feature_names())), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            np.empty((0,), dtype=object),
            pd.DataFrame(),
        )
    return (
        np.vstack(Xs),
        np.concatenate(y_anys),
        np.vstack(y_subs),
        np.concatenate(gs),
        pd.concat(metas, ignore_index=True),
    )


def split_tlvmc_subjects_before_windowing(
    refs: Sequence[TLVMCRecordingRef],
    n_folds: int = 5,
    random_state: int = 42,
) -> List[Tuple[List[str], List[str]]]:
    """
    Assign unique Subjects into disjoint folds BEFORE any window extraction,
    stratified by cohort membership (`tdcsfog`, `defog`, or `both`) so both lab
    and home subjects are balanced across folds with zero subject leakage.
    """
    subj_cohorts: Dict[str, set[str]] = {}
    for r in refs:
        subj_cohorts.setdefault(r.subject_id, set()).add(r.cohort)

    strata: Dict[str, List[str]] = {}
    for subj, cset in sorted(subj_cohorts.items()):
        key = "+".join(sorted(cset))
        strata.setdefault(key, []).append(subj)

    all_subjects = sorted(subj_cohorts.keys())
    eff_folds = min(n_folds, len(all_subjects))
    rng = np.random.default_rng(random_state)

    buckets: List[List[str]] = [[] for _ in range(eff_folds)]
    cursor = 0
    for key in sorted(strata.keys()):
        arr = list(strata[key])
        rng.shuffle(arr)
        for s in arr:
            buckets[cursor % eff_folds].append(s)
            cursor += 1

    all_set = set(all_subjects)
    splits: List[Tuple[List[str], List[str]]] = []
    for f in range(eff_folds):
        val_s = sorted(buckets[f])
        train_s = sorted(all_set.difference(val_s))
        if set(train_s).intersection(val_s):
            raise AssertionError(f"Subject overlap detected in TLVMC fold {f}")
        splits.append((train_s, val_s))
    return splits


def _build_tlvmc_models(random_state: int) -> Dict[str, Tuple[str, Callable[[], Any]]]:
    return {
        "dummy_prior": (
            "no_skill_baseline",
            lambda: DummyClassifier(strategy="prior"),
        ),
        "logistic_regression_l2": (
            "simple_signal_feature_baseline",
            lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=random_state)),
            ]),
        ),
        "hist_gradient_boosting": (
            "complex_nonlinear_comparison",
            lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=5,
                        max_iter=150,
                        learning_rate=0.05,
                        min_samples_leaf=30,
                        random_state=random_state,
                    ),
                ),
            ]),
        ),
    }


def _evaluate_binary_oof(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    config: TLVMCProtocolConfig,
) -> Dict[str, Any]:
    def _f1_05(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0))

    return {
        "any_fog_auprc_primary": _binary_cluster_bootstrap_ci(
            y_true, y_prob, groups, average_precision_score, config.n_bootstraps, config.alpha, config.random_state
        ),
        "any_fog_auroc": _binary_cluster_bootstrap_ci(
            y_true, y_prob, groups, roc_auc_score, config.n_bootstraps, config.alpha, config.random_state + 1
        ),
        "any_fog_brier": _binary_cluster_bootstrap_ci(
            y_true, y_prob, groups, brier_score_loss, config.n_bootstraps, config.alpha, config.random_state + 2
        ),
        "any_fog_f1_at_0_5": _binary_cluster_bootstrap_ci(
            y_true, y_prob, groups, _f1_05, config.n_bootstraps, config.alpha, config.random_state + 3
        ),
    }


def run_tlvmc_fog_study(
    config: TLVMCProtocolConfig,
    refs: Optional[Sequence[TLVMCRecordingRef]] = None,
    in_memory_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    inventory_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute the leakage-safe TLVMC Freezing of Gait study:
    1. Split unique Subjects BEFORE windowing (5-fold CV).
    2. Fit/evaluate binary any-FoG + 3-subtype mAP (StartHesitation, Turn, Walking).
    3. Optionally evaluate cross-domain transfer (tdcsfog lab <-> defog home) excluding
       any shared Subject IDs.
    4. Export Stage E manifest, frozen protocol, predictions, and tracker record locally.
    """
    if refs is None:
        refs, inventory_audit = discover_tlvmc_recordings(config.data_dir, config)
    elif inventory_audit is None:
        inventory_audit = {
            "data_dir": "in_memory_fixture",
            "n_total_recordings": len(refs),
            "n_total_unique_subjects": len({r.subject_id for r in refs}),
        }

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    refs_by_subject: Dict[str, List[TLVMCRecordingRef]] = {}
    for r in refs:
        refs_by_subject.setdefault(r.subject_id, []).append(r)

    splits = split_tlvmc_subjects_before_windowing(
        refs, n_folds=config.n_folds, random_state=config.random_state
    )
    fold_assignments = {f"fold_{i}": va_s for i, (_, va_s) in enumerate(splits)}

    tracker: Optional[LocalExperimentTracker] = None
    run_id: Optional[str] = None
    if config.track_experiments:
        tracker = LocalExperimentTracker(
            db_path=out_dir / "experiments.db",
            experiment_name=config.experiment_name,
        )
        run_id = tracker.start_run(
            run_name=f"{config.study_name}_k{len(splits)}_seed{config.random_state}",
            params=config.model_dump(),
            tags={"dataset": "kaggle_tlvmc_fog", "research_only": True},
            dataset_sha256=inventory_audit.get("inventory_sha256"),
            output_dir=out_dir,
        )

    model_builders = _build_tlvmc_models(config.random_state)
    oof_y_any_list: List[np.ndarray] = []
    oof_y_sub_list: List[np.ndarray] = []
    oof_g_list: List[np.ndarray] = []
    oof_probs: Dict[str, List[np.ndarray]] = {m: [] for m in model_builders}
    oof_sub_probs: Dict[str, List[np.ndarray]] = {m: [] for m in model_builders}
    pred_frames: List[pd.DataFrame] = []

    try:
        for fold_idx, (tr_subjs, va_subjs) in enumerate(splits):
            if set(tr_subjs).intersection(va_subjs):
                raise AssertionError(f"Participant leakage in TLVMC fold {fold_idx}")

            X_tr, y_tr, ys_tr, g_tr, _ = _extract_windows_for_subjects(
                tr_subjs, refs_by_subject, config, in_memory_dfs
            )
            X_va, y_va, ys_va, g_va, meta_va = _extract_windows_for_subjects(
                va_subjs, refs_by_subject, config, in_memory_dfs
            )
            if len(y_tr) == 0 or len(y_va) == 0:
                continue
            if set(g_tr.tolist()).intersection(set(g_va.tolist())):
                raise AssertionError(f"Windowed subject overlap in TLVMC fold {fold_idx}")

            oof_y_any_list.append(y_va)
            oof_y_sub_list.append(ys_va)
            oof_g_list.append(g_va)

            for m_name, (role, builder) in model_builders.items():
                # 1. Binary any-FoG detector
                est = builder()
                est.fit(X_tr, y_tr)
                if len(est.classes_) == 2:
                    p_any = est.predict_proba(X_va)[:, 1]
                else:
                    p_any = np.full(len(y_va), float(est.classes_[0]), dtype=np.float64)
                oof_probs[m_name].append(p_any)

                # 2. Per-subtype detectors (StartHesitation, Turn, Walking)
                sub_p = np.zeros((len(y_va), 3), dtype=np.float64)
                for c_idx in range(3):
                    y_c_tr = ys_tr[:, c_idx]
                    if len(np.unique(y_c_tr)) < 2:
                        sub_p[:, c_idx] = float(y_c_tr.mean())
                    else:
                        est_c = builder()
                        est_c.fit(X_tr, y_c_tr)
                        sub_p[:, c_idx] = est_c.predict_proba(X_va)[:, 1]
                oof_sub_probs[m_name].append(sub_p)

                pf = meta_va.copy()
                pf["model"] = m_name
                pf["role"] = role
                pf["fold"] = fold_idx
                pf["prob_any_fog"] = p_any
                pf["prob_StartHesitation"] = sub_p[:, 0]
                pf["prob_Turn"] = sub_p[:, 1]
                pf["prob_Walking"] = sub_p[:, 2]
                pred_frames.append(pf)

        y_all = np.concatenate(oof_y_any_list)
        ys_all = np.vstack(oof_y_sub_list)
        g_all = np.concatenate(oof_g_list)
        probs_all = {m: np.concatenate(v) for m, v in oof_probs.items()}
        sub_probs_all = {m: np.vstack(v) for m, v in oof_sub_probs.items()}

        pooled_models: Dict[str, Any] = {}
        for m_name, (role, _) in model_builders.items():
            p = probs_all[m_name]
            sp = sub_probs_all[m_name]
            res = {"role": role, **_evaluate_binary_oof(y_all, p, g_all, config)}

            subtype_aps: Dict[str, Any] = {}
            valid_aps: List[float] = []
            for c_idx, ev_name in enumerate(TLVMC_EVENT_COLS):
                if len(np.unique(ys_all[:, c_idx])) == 2:
                    ap = float(average_precision_score(ys_all[:, c_idx], sp[:, c_idx]))
                    subtype_aps[ev_name] = ap
                    valid_aps.append(ap)
                else:
                    subtype_aps[ev_name] = None
            res["subtype_auprc"] = subtype_aps
            res["subtype_mean_ap"] = float(np.mean(valid_aps)) if valid_aps else float("nan")

            if m_name != "dummy_prior":
                res["vs_dummy_prior"] = {
                    "auprc_diff": _paired_binary_cluster_bootstrap_diff(
                        y_all, p, probs_all["dummy_prior"], g_all, average_precision_score,
                        config.n_bootstraps, config.alpha, config.random_state + 10,
                    ),
                    "auroc_diff": _paired_binary_cluster_bootstrap_diff(
                        y_all, p, probs_all["dummy_prior"], g_all, roc_auc_score,
                        config.n_bootstraps, config.alpha, config.random_state + 11,
                    ),
                }
            pooled_models[m_name] = res

        # Optional cross-domain transfer (lab tdcsfog <-> home defog), excluding shared subjects
        cross_domain: Dict[str, Any] = {}
        if config.run_cross_domain_transfer:
            refs_by_cohort: Dict[str, Dict[str, List[TLVMCRecordingRef]]] = {"tdcsfog": {}, "defog": {}}
            for r in refs:
                refs_by_cohort.setdefault(r.cohort, {}).setdefault(r.subject_id, []).append(r)

            for src_cohort, dst_cohort in (("tdcsfog", "defog"), ("defog", "tdcsfog")):
                src_subjs = set(refs_by_cohort.get(src_cohort, {}).keys())
                dst_subjs = set(refs_by_cohort.get(dst_cohort, {}).keys())
                shared = sorted(src_subjs.intersection(dst_subjs))
                dst_disjoint = sorted(dst_subjs.difference(src_subjs))
                src_sorted = sorted(src_subjs)

                if not src_sorted or not dst_disjoint:
                    continue

                X_src, y_src, _, _, _ = _extract_windows_for_subjects(
                    src_sorted, refs_by_cohort[src_cohort], config, in_memory_dfs
                )
                X_dst, y_dst, _, g_dst, _ = _extract_windows_for_subjects(
                    dst_disjoint, refs_by_cohort[dst_cohort], config, in_memory_dfs
                )
                if len(y_src) == 0 or len(y_dst) == 0 or len(np.unique(y_src)) < 2 or len(np.unique(y_dst)) < 2:
                    continue

                dir_key = f"{src_cohort}_to_{dst_cohort}"
                dir_models: Dict[str, Any] = {}
                for m_name, (role, builder) in model_builders.items():
                    est = builder()
                    est.fit(X_src, y_src)
                    p_dst = est.predict_proba(X_dst)[:, 1]
                    dir_models[m_name] = {
                        "role": role,
                        **_evaluate_binary_oof(y_dst, p_dst, g_dst, config),
                    }
                cross_domain[dir_key] = {
                    "train_cohort": src_cohort,
                    "test_cohort": dst_cohort,
                    "n_train_subjects": len(src_sorted),
                    "n_test_subjects_disjoint": len(dst_disjoint),
                    "excluded_shared_subjects": shared,
                    "n_train_windows": int(len(y_src)),
                    "n_test_windows": int(len(y_dst)),
                    "test_freeze_prevalence": float(y_dst.mean()),
                    "models": dir_models,
                }

        protocol_path = out_dir / "frozen_protocol.json"
        protocol_path.write_text(json.dumps(config.model_dump(), indent=2), encoding="utf-8")

        preds_path = out_dir / "per_fold_predictions.csv"
        pd.concat(pred_frames, ignore_index=True).to_csv(preds_path, index=False)

        summary = {
            "stage": "TLVMC_large_cohort_fog_event_detection",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "intended_use": config.intended_use,
            "research_question": config.research_question,
            "cohort_summary": {
                "n_recordings": len(refs),
                "n_unique_subjects": len(refs_by_subject),
                "n_total_windows": int(len(y_all)),
                "n_any_fog_windows": int(y_all.sum()),
                "any_fog_prevalence": float(y_all.mean()),
                "subtype_positive_windows": {
                    ev: int(ys_all[:, i].sum()) for i, ev in enumerate(TLVMC_EVENT_COLS)
                },
                "n_features": len(tlvmc_feature_names()),
                "feature_names": tlvmc_feature_names(),
            },
            "pooled_cv_models": pooled_models,
            "cross_domain_transfer": cross_domain,
        }
        summary_path = out_dir / "tlvmc_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        manifest = {
            "manifest_version": "1.0.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline_name": "tlvmc_parkinsons_fog_scaleup",
            "experiment_run_id": run_id,
            "git": _get_git_status(),
            "runtime_environment": _get_runtime_environment(),
            "dataset": {
                "source_url": config.source_url,
                "license_note": config.license_note,
                "inventory_audit": inventory_audit,
            },
            "frozen_protocol": config.model_dump(),
            "validation": {
                "scheme": f"{len(splits)}-fold whole-Subject split BEFORE windowing + cross-domain transfer",
                "random_state": config.random_state,
                "fold_assignments_by_subject": fold_assignments,
                "leakage_controls": [
                    "Whole Subjects split into folds strictly prior to window extraction",
                    "tDCS-FOG harmonized from m/s^2 to g (/9.80665) and windowed at native 128 Hz; DeFOG at 100 Hz",
                    "DeFOG windows strictly confined to contiguous Valid==1 & Task==1 segments",
                    "Cross-domain transfer excludes any Subject ID present in both tdcsfog and defog",
                    "Whole-participant cluster bootstrap for 95% CIs",
                ],
            },
            "local_artifacts": {
                "frozen_protocol.json": compute_file_sha256(protocol_path),
                "tlvmc_summary.json": compute_file_sha256(summary_path),
                "per_fold_predictions.csv": compute_file_sha256(preds_path),
            },
            "governance": {
                "intended_use": config.intended_use,
                "clinical_clearance": "None — research and learning exercise only.",
            },
        }
        manifest_path = out_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if tracker and run_id:
            for m_name in ("logistic_regression_l2", "hist_gradient_boosting"):
                ms = pooled_models[m_name]
                tracker.log_metrics(
                    {
                        f"{m_name}_any_fog_auprc": ms["any_fog_auprc_primary"]["point"],
                        f"{m_name}_any_fog_auroc": ms["any_fog_auroc"]["point"],
                        f"{m_name}_any_fog_brier": ms["any_fog_brier"]["point"],
                        f"{m_name}_subtype_map": ms["subtype_mean_ap"],
                    },
                    run_id=run_id,
                )
            tracker.log_artifact("tlvmc_summary", summary_path, run_id=run_id)
            tracker.log_artifact("run_manifest", manifest_path, run_id=run_id)
            tracker.end_run(status="COMPLETED", run_id=run_id)

        return {"summary": summary, "manifest": manifest, "output_dir": str(out_dir)}

    except Exception:
        if tracker and run_id:
            tracker.end_run(status="FAILED", run_id=run_id)
        raise
