"""
Leakage-Safe UCI 245 Daphnet Freezing-of-Gait Event-Detection Pipeline (Stages D & E).

Implements Stage D of docs/PARKINSONS_DATA_TRAINING_PLAN.md:
- Separate wearable-accelerometer learning exercise (detecting annotated freeze vs
  no-freeze segments — NOT disease progression or real-world clinical validation).
- Enforces strict participant-level splitting BEFORE signal windowing so neighboring
  overlapping windows from one participant never cross train/validation boundaries.
- Filters out label 0 (not part of experiment) and extracts windows strictly inside
  contiguous experimental segments of individual recordings (no bridging across gaps
  or files).
- Compares a no-skill prior baseline, a simple regularized linear signal-feature
  baseline (time + Bächlin/Moore Freeze Index spectral features), and a more complex
  non-linear HistGradientBoostingClassifier after fixing the split and event metrics.
- Reports AUPRC (primary), AUROC, Brier score, and F1 with whole-participant cluster
  bootstrap 95% CIs, plus Stage E reproducible manifest and experiment tracking.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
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
from sklearn.model_selection import StratifiedKFold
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

DAPHNET_CHANNEL_NAMES: Tuple[str, ...] = (
    "ankle_hf",
    "ankle_v",
    "ankle_hl",
    "thigh_hf",
    "thigh_v",
    "thigh_hl",
    "trunk_hf",
    "trunk_v",
    "trunk_hl",
)


@dataclass(frozen=True)
class DaphnetRecording:
    """Raw single recording run for one Daphnet participant."""

    subject_id: str
    recording_id: str
    timestamps_ms: np.ndarray
    signals: np.ndarray  # shape (n_samples, 9)
    annotations: np.ndarray  # shape (n_samples,), values in {0, 1, 2}


class DaphnetProtocolConfig(BaseModel):
    """Frozen protocol configuration for UCI 245 Daphnet Stage D."""

    study_name: str = Field(default="uci-daphnet-fog-stage-d")
    intended_use: str = Field(
        default=(
            "Research and methodological learning exercise only; wearable accelerometer "
            "freezing-of-gait event detection, not progression modeling and not clinical validation."
        )
    )
    research_question: str = Field(
        default=(
            "Can simple time- and frequency-domain acceleration features detect annotated "
            "freezing-of-gait windows in unseen participants when splitting strictly by "
            "participant prior to windowing?"
        )
    )

    data_path: str = Field(default="data/real_world/daphnet_freezing_of_gait.zip")
    dataset_name: str = Field(default="Daphnet Freezing of Gait (UCI 245)")
    source_url: str = Field(
        default="https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait"
    )
    doi: str = Field(default="10.24432/C56K78")
    license: str = Field(default="CC BY 4.0")
    attribution: str = Field(
        default=(
            "Bächlin M, Plotnik M, Roggen D, Maidan I, Hausdorff JM, Giladi N, Tröster G (2010), "
            "IEEE Transactions on Information Technology in Biomedicine, 14(2):436-446."
        )
    )
    expected_sha256: Optional[str] = Field(
        default="27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399"
    )

    sampling_rate_hz: float = Field(default=64.0, gt=0.0)
    window_samples: int = Field(default=256, ge=16)
    step_samples: int = Field(default=128, ge=1)
    freeze_fraction_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    locomotor_band_hz: Tuple[float, float] = Field(default=(0.5, 3.0))
    freeze_band_hz: Tuple[float, float] = Field(default=(3.0, 8.0))

    n_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = Field(default=42, ge=0)
    n_bootstraps: int = Field(default=1000, ge=100)
    alpha: float = Field(default=0.05, gt=0.0, le=0.5)

    output_dir: str = Field(default="results/uci_parkinsons_daphnet_stage_d")
    track_experiments: bool = Field(default=True)
    experiment_name: str = Field(default="uci_parkinsons_daphnet_stage_d")

    @model_validator(mode="after")
    def _validate_protocol(self) -> "DaphnetProtocolConfig":
        if "research" not in self.intended_use.lower():
            raise ValueError("intended_use must explicitly state research-only scope")
        if self.step_samples > self.window_samples:
            raise ValueError("step_samples must be <= window_samples")
        if self.locomotor_band_hz[0] >= self.locomotor_band_hz[1]:
            raise ValueError("locomotor_band_hz must be an increasing (low, high) pair")
        if self.freeze_band_hz[0] >= self.freeze_band_hz[1]:
            raise ValueError("freeze_band_hz must be an increasing (low, high) pair")
        return self

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "DaphnetProtocolConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {yaml_path}")
        study = raw.get("study", {})
        dataset = raw.get("dataset", {})
        protocol = raw.get("protocol", {})
        validation = raw.get("validation", {})
        output = raw.get("output", {})
        loco = tuple(float(x) for x in protocol.get("locomotor_band_hz", [0.5, 3.0]))
        frz = tuple(float(x) for x in protocol.get("freeze_band_hz", [3.0, 8.0]))
        return cls(
            study_name=study.get("name", "uci-daphnet-fog-stage-d"),
            intended_use=study.get("intended_use", ""),
            research_question=study.get("research_question", ""),
            data_path=dataset.get("local_path", "data/real_world/daphnet_freezing_of_gait.zip"),
            dataset_name=dataset.get("name", "Daphnet Freezing of Gait (UCI 245)"),
            source_url=dataset.get("source_url", ""),
            doi=dataset.get("doi", "10.24432/C56K78"),
            license=dataset.get("license", "CC BY 4.0"),
            attribution=dataset.get("attribution", ""),
            expected_sha256=dataset.get("expected_sha256"),
            sampling_rate_hz=float(protocol.get("sampling_rate_hz", 64.0)),
            window_samples=int(protocol.get("window_samples", 256)),
            step_samples=int(protocol.get("step_samples", 128)),
            freeze_fraction_threshold=float(protocol.get("freeze_fraction_threshold", 0.5)),
            locomotor_band_hz=(loco[0], loco[1]),
            freeze_band_hz=(frz[0], frz[1]),
            n_folds=int(validation.get("n_folds", 5)),
            random_state=int(validation.get("random_state", 42)),
            n_bootstraps=int(validation.get("n_bootstraps", 1000)),
            alpha=float(validation.get("alpha", 0.05)),
            output_dir=output.get("directory", "results/uci_parkinsons_daphnet_stage_d"),
            track_experiments=bool(output.get("track_experiments", True)),
            experiment_name=output.get("experiment_name", "uci_parkinsons_daphnet_stage_d"),
        )


def load_daphnet_recordings(zip_path: Union[str, Path]) -> List[DaphnetRecording]:
    """Load all 17 Daphnet recordings from the local UCI ZIP archive without modifying it."""
    path = Path(zip_path)
    if not path.is_file():
        raise FileNotFoundError(f"Daphnet ZIP archive not found: {path}")

    recordings: List[DaphnetRecording] = []
    with zipfile.ZipFile(path) as zf:
        txt_entries = sorted(
            n for n in zf.namelist() if n.endswith(".txt") and "dataset/" in n.lower()
        )
        for entry in txt_entries:
            fname = Path(entry).name
            stem = Path(entry).stem  # e.g., S01R01
            subject_id = stem[:3]
            arr = np.loadtxt(io.BytesIO(zf.read(entry)), dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 11:
                raise ValueError(f"Unexpected Daphnet array shape {arr.shape} in {fname}")
            recordings.append(
                DaphnetRecording(
                    subject_id=subject_id,
                    recording_id=stem,
                    timestamps_ms=arr[:, 0],
                    signals=arr[:, 1:10],
                    annotations=arr[:, 10].astype(np.int64),
                )
            )
    return recordings


def daphnet_feature_names() -> List[str]:
    """Ordered names of the 54 per-window signal features (9 channels x 6 stats)."""
    names: List[str] = []
    for ch in DAPHNET_CHANNEL_NAMES:
        names.extend([
            f"{ch}_mean",
            f"{ch}_std",
            f"{ch}_rms_ac",
            f"{ch}_locomotor_power",
            f"{ch}_freeze_power",
            f"{ch}_freeze_index",
        ])
    return names


def extract_windows_for_recordings(
    recordings: Sequence[DaphnetRecording],
    config: DaphnetProtocolConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Extract signal-feature windows strictly within contiguous experimental segments
    (annotation in {1, 2}) of each recording. Never bridges across annotation==0 gaps,
    recording boundaries, or participants.
    """
    win = config.window_samples
    step = config.step_samples
    freqs = np.fft.rfftfreq(win, d=1.0 / config.sampling_rate_hz)
    loco_mask = (freqs >= config.locomotor_band_hz[0]) & (freqs <= config.locomotor_band_hz[1])
    frz_mask = (freqs >= config.freeze_band_hz[0]) & (freqs <= config.freeze_band_hz[1])

    X_blocks: List[np.ndarray] = []
    y_blocks: List[np.ndarray] = []
    g_blocks: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []

    for rec in recordings:
        valid = rec.annotations != 0
        if not np.any(valid):
            continue
        # Find contiguous runs of valid experimental samples (annotation in {1, 2})
        padded = np.concatenate(([False], valid, [False]))
        edges = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)

        for seg_start, seg_end in zip(starts, ends):
            seg_len = int(seg_end - seg_start)
            if seg_len < win:
                continue

            win_starts = np.arange(seg_start, seg_end - win + 1, step, dtype=int)
            n_w = len(win_starts)
            if n_w == 0:
                continue

            # Build window tensor (n_w, win, 9) via index matrix
            offsets = win_starts[:, None] + np.arange(win)[None, :]
            sig_w = rec.signals[offsets]  # (n_w, win, 9)
            ann_w = rec.annotations[offsets]  # (n_w, win)

            # Time-domain features
            mean_f = sig_w.mean(axis=1)  # (n_w, 9)
            centered = sig_w - mean_f[:, None, :]
            std_f = centered.std(axis=1)
            rms_ac = np.sqrt(np.mean(centered ** 2, axis=1))

            # Frequency-domain features (vectorized rFFT on zero-meaned windows)
            spec = np.abs(np.fft.rfft(centered, axis=1)) ** 2 / float(win)
            loco_p = spec[:, loco_mask, :].mean(axis=1)
            frz_p = spec[:, frz_mask, :].mean(axis=1)
            frz_idx = frz_p / (loco_p + 1e-6)

            # Interleave 6 features per channel -> (n_w, 54)
            feats = np.stack([mean_f, std_f, rms_ac, loco_p, frz_p, frz_idx], axis=2).reshape(n_w, -1)
            freeze_frac = (ann_w == 2).mean(axis=1)
            labels = (freeze_frac >= config.freeze_fraction_threshold).astype(np.int64)

            X_blocks.append(feats)
            y_blocks.append(labels)
            g_blocks.append(np.full(n_w, rec.subject_id, dtype=object))

            t_start = rec.timestamps_ms[win_starts]
            t_end = rec.timestamps_ms[win_starts + win - 1]
            for i in range(n_w):
                meta_rows.append({
                    "subject_id": rec.subject_id,
                    "recording_id": rec.recording_id,
                    "window_start_idx": int(win_starts[i]),
                    "window_start_ms": float(t_start[i]),
                    "window_end_ms": float(t_end[i]),
                    "freeze_fraction": float(freeze_frac[i]),
                    "y_true": int(labels[i]),
                })

    if not X_blocks:
        return (
            np.empty((0, len(DAPHNET_CHANNEL_NAMES) * 6), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=object),
            pd.DataFrame(),
        )

    X = np.vstack(X_blocks)
    y = np.concatenate(y_blocks)
    groups = np.concatenate(g_blocks)
    meta_df = pd.DataFrame(meta_rows)
    return X, y, groups, meta_df


def split_participants_before_windowing(
    recordings: Sequence[DaphnetRecording],
    n_folds: int = 5,
    random_state: int = 42,
) -> List[Tuple[List[str], List[str]]]:
    """
    Assign whole participants into disjoint train/validation folds BEFORE any signal
    windowing occurs. Stratifies participants by whether they exhibit freeze events
    so every validation fold contains positive freeze examples.
    """
    subj_has_fog: Dict[str, int] = {}
    for rec in recordings:
        has_fog = int(np.any(rec.annotations == 2))
        subj_has_fog[rec.subject_id] = max(subj_has_fog.get(rec.subject_id, 0), has_fog)

    subjects = np.array(sorted(subj_has_fog.keys()))
    strat_labels = np.array([subj_has_fog[s] for s in subjects], dtype=int)

    eff_folds = min(n_folds, len(subjects))
    # Use StratifiedKFold if both classes have at least eff_folds? Usually 2 subjects have 0 FoG
    # and 8 have FoG: StratifiedKFold puts at most 1 non-FoG subject per fold!
    # When min class count < eff_folds, manually distribute each stratum round-robin deterministically.
    rng = np.random.default_rng(random_state)
    pos_subj = subjects[strat_labels == 1].copy()
    neg_subj = subjects[strat_labels == 0].copy()
    rng.shuffle(pos_subj)
    rng.shuffle(neg_subj)

    fold_buckets: List[List[str]] = [[] for _ in range(eff_folds)]
    for i, s in enumerate(pos_subj):
        fold_buckets[i % eff_folds].append(str(s))
    for i, s in enumerate(neg_subj):
        fold_buckets[(eff_folds - 1 - i) % eff_folds].append(str(s))

    all_subj_set = set(subjects.tolist())
    splits: List[Tuple[List[str], List[str]]] = []
    for f in range(eff_folds):
        val_subjs = sorted(fold_buckets[f])
        train_subjs = sorted(all_subj_set.difference(val_subjs))
        if set(train_subjs).intersection(val_subjs):
            raise AssertionError(f"Participant leakage detected in Daphnet fold {f}")
        splits.append((train_subjs, val_subjs))
    return splits


def run_daphnet_stage_d(
    config: DaphnetProtocolConfig,
    recordings: Optional[Sequence[DaphnetRecording]] = None,
    verify_hash: bool = True,
) -> Dict[str, Any]:
    """
    Execute Stage D & Stage E for UCI 245 Daphnet Freezing of Gait.
    Strictly splits participants BEFORE signal windowing.
    """
    data_path = Path(config.data_path)
    actual_sha256: Optional[str] = None
    file_size_bytes: Optional[int] = None

    if recordings is None:
        if not data_path.is_file():
            raise FileNotFoundError(f"Daphnet ZIP archive not found: {data_path}")
        actual_sha256 = compute_file_sha256(data_path)
        file_size_bytes = data_path.stat().st_size
        if verify_hash and config.expected_sha256 and actual_sha256 != config.expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {data_path}: expected {config.expected_sha256}, got {actual_sha256}"
            )
        recordings = load_daphnet_recordings(data_path)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Split participants strictly BEFORE windowing
    participant_splits = split_participants_before_windowing(
        recordings, n_folds=config.n_folds, random_state=config.random_state
    )
    recs_by_subject: Dict[str, List[DaphnetRecording]] = {}
    for rec in recordings:
        recs_by_subject.setdefault(rec.subject_id, []).append(rec)

    fold_assignments = {f"fold_{i}": val_s for i, (_, val_s) in enumerate(participant_splits)}

    tracker: Optional[LocalExperimentTracker] = None
    run_id: Optional[str] = None
    if config.track_experiments:
        tracker = LocalExperimentTracker(
            db_path=out_dir / "experiments.db",
            experiment_name=config.experiment_name,
        )
        run_id = tracker.start_run(
            run_name=f"{config.study_name}_k{len(participant_splits)}_seed{config.random_state}",
            params=config.model_dump(),
            tags={"stage": "D", "dataset": "uci_245_daphnet", "doi": config.doi, "research_only": True},
            dataset_sha256=actual_sha256,
            output_dir=out_dir,
        )

    model_builders: Dict[str, Tuple[str, Callable[[], Any]]] = {
        "dummy_prior": (
            "no_skill_baseline",
            lambda: DummyClassifier(strategy="prior"),
        ),
        "logistic_regression_l2": (
            "simple_signal_feature_baseline",
            lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=config.random_state)),
            ]),
        ),
        "hist_gradient_boosting": (
            "complex_nonlinear_comparison",
            lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        max_iter=150,
                        learning_rate=0.05,
                        min_samples_leaf=20,
                        random_state=config.random_state,
                    ),
                ),
            ]),
        ),
    }

    oof_y_list: List[np.ndarray] = []
    oof_g_list: List[np.ndarray] = []
    oof_probs_by_model: Dict[str, List[np.ndarray]] = {m: [] for m in model_builders}
    fold_metrics_by_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_builders}
    pred_frames: List[pd.DataFrame] = []

    try:
        for fold_idx, (train_subjs, val_subjs) in enumerate(participant_splits):
            if set(train_subjs).intersection(val_subjs):
                raise AssertionError(f"Participant leakage in Daphnet fold {fold_idx}")

            # Window training and validation participants independently AFTER splitting
            train_recs = [r for s in train_subjs for r in recs_by_subject[s]]
            val_recs = [r for s in val_subjs for r in recs_by_subject[s]]

            X_tr, y_tr, g_tr, _ = extract_windows_for_recordings(train_recs, config)
            X_va, y_va, g_va, meta_va = extract_windows_for_recordings(val_recs, config)

            if set(g_tr.tolist()).intersection(set(g_va.tolist())):
                raise AssertionError(f"Windowed participant overlap in Daphnet fold {fold_idx}")

            oof_y_list.append(y_va)
            oof_g_list.append(g_va)

            for m_name, (role, builder) in model_builders.items():
                est = builder()
                est.fit(X_tr, y_tr)
                probs = est.predict_proba(X_va)[:, 1]
                oof_probs_by_model[m_name].append(probs)

                has_both = len(np.unique(y_va)) == 2
                fold_metrics_by_model[m_name].append({
                    "fold": fold_idx,
                    "val_subjects": val_subjs,
                    "n_val_windows": int(len(y_va)),
                    "n_val_freeze_windows": int(y_va.sum()),
                    "auprc": float(average_precision_score(y_va, probs)) if has_both else float("nan"),
                    "auroc": float(roc_auc_score(y_va, probs)) if has_both else float("nan"),
                    "brier": float(brier_score_loss(y_va, probs)),
                    "f1_at_0_5": float(f1_score(y_va, (probs >= 0.5).astype(int), zero_division=0)),
                })

                pf = meta_va.copy()
                pf["model"] = m_name
                pf["role"] = role
                pf["fold"] = fold_idx
                pf["y_prob"] = probs
                pf["y_pred_0_5"] = (probs >= 0.5).astype(int)
                pred_frames.append(pf)

        y_all = np.concatenate(oof_y_list)
        g_all = np.concatenate(oof_g_list)
        probs_all = {m: np.concatenate(v) for m, v in oof_probs_by_model.items()}

        def _f1_05(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0))

        models_summary: Dict[str, Any] = {}
        for m_name, (role, _) in model_builders.items():
            p = probs_all[m_name]
            models_summary[m_name] = {
                "role": role,
                "oof_auprc_primary": _binary_cluster_bootstrap_ci(
                    y_all, p, g_all, average_precision_score, config.n_bootstraps, config.alpha, config.random_state
                ),
                "oof_auroc": _binary_cluster_bootstrap_ci(
                    y_all, p, g_all, roc_auc_score, config.n_bootstraps, config.alpha, config.random_state + 1
                ),
                "oof_brier": _binary_cluster_bootstrap_ci(
                    y_all, p, g_all, brier_score_loss, config.n_bootstraps, config.alpha, config.random_state + 2
                ),
                "oof_f1_at_0_5": _binary_cluster_bootstrap_ci(
                    y_all, p, g_all, _f1_05, config.n_bootstraps, config.alpha, config.random_state + 3
                ),
                "fold_metrics": fold_metrics_by_model[m_name],
            }
            if m_name != "dummy_prior":
                models_summary[m_name]["vs_dummy_prior"] = {
                    "auprc_diff": _paired_binary_cluster_bootstrap_diff(
                        y_all, p, probs_all["dummy_prior"], g_all, average_precision_score,
                        config.n_bootstraps, config.alpha, config.random_state + 10,
                    ),
                    "auroc_diff": _paired_binary_cluster_bootstrap_diff(
                        y_all, p, probs_all["dummy_prior"], g_all, roc_auc_score,
                        config.n_bootstraps, config.alpha, config.random_state + 11,
                    ),
                    "brier_diff": _paired_binary_cluster_bootstrap_diff(
                        y_all, p, probs_all["dummy_prior"], g_all, brier_score_loss,
                        config.n_bootstraps, config.alpha, config.random_state + 12,
                    ),
                }

        # Paired comparison: complex model vs simple linear signal-feature baseline
        models_summary["hist_gradient_boosting"]["vs_logistic_regression_l2"] = {
            "auprc_diff": _paired_binary_cluster_bootstrap_diff(
                y_all, probs_all["hist_gradient_boosting"], probs_all["logistic_regression_l2"],
                g_all, average_precision_score, config.n_bootstraps, config.alpha, config.random_state + 20,
            ),
            "auroc_diff": _paired_binary_cluster_bootstrap_diff(
                y_all, probs_all["hist_gradient_boosting"], probs_all["logistic_regression_l2"],
                g_all, roc_auc_score, config.n_bootstraps, config.alpha, config.random_state + 21,
            ),
        }

        protocol_path = out_dir / "frozen_protocol.json"
        protocol_path.write_text(json.dumps(config.model_dump(), indent=2), encoding="utf-8")

        preds_path = out_dir / "per_fold_predictions.csv"
        pd.concat(pred_frames, ignore_index=True).to_csv(preds_path, index=False)

        subj_window_counts = (
            pd.DataFrame({"subject_id": g_all, "y": y_all})
            .groupby("subject_id")
            .agg(n_windows=("y", "size"), n_freeze=("y", "sum"))
            .to_dict(orient="index")
        )

        summary = {
            "stage": "D_wearable_event_detection_daphnet",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "intended_use": config.intended_use,
            "research_question": config.research_question,
            "scope_caveat": (
                "Small lab-recorded wearable cohort (10 participants, 2 without freeze events). "
                "Supports method practice on split-before-windowing validation only — not claims "
                "about reliable real-world detection or future disease progression."
            ),
            "cohort_summary": {
                "n_participants": len(recs_by_subject),
                "n_recordings": len(recordings),
                "n_total_windows": int(len(y_all)),
                "n_freeze_windows": int(y_all.sum()),
                "freeze_window_prevalence": float(y_all.mean()),
                "n_features": len(daphnet_feature_names()),
                "feature_names": daphnet_feature_names(),
                "per_subject_windows": subj_window_counts,
            },
            "models": models_summary,
        }
        summary_path = out_dir / "stage_d_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        manifest = {
            "manifest_version": "1.0.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline_name": "uci_daphnet_fog_stage_d",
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
                "file_size_bytes": file_size_bytes,
                "sha256": actual_sha256,
                "hash_verified": bool(
                    actual_sha256 is None or config.expected_sha256 is None or actual_sha256 == config.expected_sha256
                ),
            },
            "frozen_protocol": config.model_dump(),
            "validation": {
                "scheme": f"{len(participant_splits)}-fold participant split BEFORE signal windowing",
                "random_state": config.random_state,
                "fold_assignments_by_subject": fold_assignments,
                "leakage_controls": [
                    "Whole participants split into folds strictly prior to window extraction",
                    "Windows extracted strictly within contiguous annotation in {1, 2} segments of single recordings",
                    "Imputation and scaling fitted strictly on training-fold windows",
                    "Whole-participant cluster bootstrap across all participants for 95% CIs",
                ],
            },
            "local_artifacts": {
                "frozen_protocol.json": compute_file_sha256(protocol_path),
                "stage_d_summary.json": compute_file_sha256(summary_path),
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
                ms = models_summary[m_name]
                tracker.log_metrics(
                    {
                        f"{m_name}_auprc": ms["oof_auprc_primary"]["point"],
                        f"{m_name}_auroc": ms["oof_auroc"]["point"],
                        f"{m_name}_brier": ms["oof_brier"]["point"],
                    },
                    run_id=run_id,
                )
            tracker.log_artifact("stage_d_summary", summary_path, run_id=run_id)
            tracker.log_artifact("run_manifest", manifest_path, run_id=run_id)
            tracker.end_run(status="COMPLETED", run_id=run_id)

        return {"summary": summary, "manifest": manifest, "output_dir": str(out_dir)}

    except Exception:
        if tracker and run_id:
            tracker.end_run(status="FAILED", run_id=run_id)
        raise
