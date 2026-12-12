"""
GPU-Accelerated Multi-Task Hybrid 1D-ResNet + Spectral Features for Kaggle TLVMC FoG.

Combines:
1. Raw 4-channel AC-centered accelerometer waveforms (per-window DC mean removed to
   eliminate static sensor-mounting/gravity orientation shift between lab tDCS-FOG
   and home DeFOG), resampled to 100 Hz `(4, 400)` with training-only augmentation
   (amplitude scaling, lateral AccML sign flip, Gaussian jitter).
2. The 33 harmonized time- and frequency-domain features (including Freeze Index)
   computed on the native window, standardized strictly inside each training fold.
3. A multi-task fusion head predicting `any_fog` (unweighted BCE for calibration)
   and the 3 subtypes (`StartHesitation`, `Turn`, `Walking`) with capped `pos_weight`.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pydantic import BaseModel, Field
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from ..tracking import LocalExperimentTracker
from .manifest import compute_file_sha256
from .tlvmc_fog import (
    STANDARD_GRAVITY_M_S2,
    TLVMC_ACCEL_COLS,
    TLVMC_EVENT_COLS,
    TLVMCProtocolConfig,
    TLVMCRecordingRef,
    compute_tlvmc_window_features,
    discover_tlvmc_recordings,
    split_tlvmc_subjects_before_windowing,
    tlvmc_feature_names,
)
from .uci_diagnostic import _binary_cluster_bootstrap_ci
from .uci_telemonitoring import _get_git_status, _get_runtime_environment

logger = logging.getLogger(__name__)


class TLVMCDLConfig(BaseModel):
    """Configuration for GPU-accelerated PyTorch Hybrid 1D-ResNet TLVMC study."""

    study_name: str = Field(default="tlvmc-parkinsons-fog-hybrid-resnet1d-gpu")
    intended_use: str = Field(
        default=(
            "Research and methodological learning exercise only; hybrid raw-signal + "
            "spectral-feature 1D-ResNet for freezing-of-gait detection, not clinical validation."
        )
    )
    data_dir: str = Field(default="data/real_world/tlvmc_fog")
    output_dir: str = Field(default="results/tlvmc_parkinsons_fog_dl")

    target_sampling_rate_hz: float = Field(default=100.0, gt=0.0)
    window_seconds: float = Field(default=4.0, gt=0.25)
    step_seconds: float = Field(default=2.0, gt=0.1)
    freeze_fraction_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    tdcsfog_sampling_rate_hz: float = Field(default=128.0, gt=0.0)
    tdcsfog_g_divisor: float = Field(default=STANDARD_GRAVITY_M_S2, gt=0.0)
    defog_sampling_rate_hz: float = Field(default=100.0, gt=0.0)
    defog_g_divisor: float = Field(default=1.0, gt=0.0)

    n_folds: int = Field(default=5, ge=2, le=10)
    epochs: int = Field(default=20, ge=1)
    batch_size: int = Field(default=256, ge=8)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=3e-4, ge=0.0)
    max_subtype_pos_weight: float = Field(default=10.0, ge=1.0)
    remove_window_dc_for_cnn: bool = Field(default=True)
    augment_train: bool = Field(default=True)
    random_state: int = Field(default=42, ge=0)
    n_bootstraps: int = Field(default=1000, ge=100)
    alpha: float = Field(default=0.05, gt=0.0, le=0.5)
    run_cross_domain_transfer: bool = Field(default=True)
    max_files_per_cohort: Optional[int] = Field(default=None, ge=1)
    use_amp: bool = Field(default=True)
    track_experiments: bool = Field(default=True)
    experiment_name: str = Field(default="tlvmc_parkinsons_fog_dl")


def _resample_windows_linear(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Vectorized linear resampling of `(n_w, n_ch, win_native)` -> `(n_w, n_ch, target_len)`."""
    _n_w, _n_ch, src_len = arr.shape
    if src_len == target_len:
        return arr.astype(np.float32, copy=False)

    pos = np.linspace(0.0, float(src_len - 1), target_len, dtype=np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, src_len - 1)
    w = (pos - lo).astype(np.float32)[None, None, :]
    out = (1.0 - w) * arr[:, :, lo] + w * arr[:, :, hi]
    return out.astype(np.float32, copy=False)


def extract_tlvmc_raw_windows_for_recording(
    ref: TLVMCRecordingRef,
    config: TLVMCDLConfig,
    df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Extract BOTH:
    - raw 4-channel windows `(n_w, 4, target_len)` (AC-centered if `remove_window_dc_for_cnn`)
    - 33 harmonized time/spectral domain features `(n_w, 33)`
    strictly inside contiguous valid segments (`Valid == 1 & Task == 1` for DeFOG).
    """
    if df is None:
        df = pd.read_csv(ref.csv_path)

    required = set(TLVMC_ACCEL_COLS) | set(TLVMC_EVENT_COLS)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Recording {ref.recording_id} missing required columns: {missing}")

    win_native = max(16, int(round(config.window_seconds * ref.sampling_rate_hz)))
    step_native = max(1, int(round(config.step_seconds * ref.sampling_rate_hz)))
    target_len = max(16, int(round(config.window_seconds * config.target_sampling_rate_hz)))
    n_tab = len(tlvmc_feature_names())

    accel = (
        df.loc[:, list(TLVMC_ACCEL_COLS)].to_numpy(dtype=np.float64)
        / float(ref.convert_to_g_divisor)
    )
    events = df.loc[:, list(TLVMC_EVENT_COLS)].to_numpy(dtype=np.int8)

    if ref.require_valid_task_mask:
        if not {"Valid", "Task"}.issubset(df.columns):
            raise ValueError(f"DeFOG recording {ref.recording_id} missing 'Valid' and/or 'Task'")
        valid_mask = (df["Valid"].to_numpy() == 1) & (df["Task"].to_numpy() == 1)
    else:
        valid_mask = np.ones(len(df), dtype=bool)
    valid_mask &= np.all(np.isfinite(accel), axis=1)

    if not np.any(valid_mask):
        return (
            np.empty((0, 4, target_len), dtype=np.float32),
            np.empty((0, n_tab), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            pd.DataFrame(),
        )

    padded = np.concatenate(([False], valid_mask, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    X_raw_blocks: List[np.ndarray] = []
    X_tab_blocks: List[np.ndarray] = []
    y_any_blocks: List[np.ndarray] = []
    y_sub_blocks: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []

    for seg_start, seg_end in zip(starts, ends):
        if int(seg_end - seg_start) < win_native:
            continue
        win_starts = np.arange(seg_start, seg_end - win_native + 1, step_native, dtype=int)
        n_w = len(win_starts)
        if n_w == 0:
            continue

        offsets = win_starts[:, None] + np.arange(win_native)[None, :]
        acc_w = accel[offsets]  # (n_w, win_native, 3)

        tab_feats = compute_tlvmc_window_features(
            acc_w, sampling_rate_hz=ref.sampling_rate_hz
        ).astype(np.float32, copy=False)

        mag_w = np.linalg.norm(acc_w, axis=2, keepdims=True)
        sig4_native = np.concatenate([acc_w, mag_w], axis=2).transpose(0, 2, 1).astype(np.float32)
        if config.remove_window_dc_for_cnn:
            sig4_native = sig4_native - sig4_native.mean(axis=2, keepdims=True)
        sig4_resamp = _resample_windows_linear(sig4_native, target_len)

        ev_w = events[offsets]
        sub_frac = ev_w.mean(axis=1)
        any_frac = (ev_w.sum(axis=2) > 0).mean(axis=1)
        y_sub = (sub_frac >= config.freeze_fraction_threshold).astype(np.int64)
        y_any = (any_frac >= config.freeze_fraction_threshold).astype(np.int64)

        X_raw_blocks.append(sig4_resamp)
        X_tab_blocks.append(tab_feats)
        y_any_blocks.append(y_any)
        y_sub_blocks.append(y_sub)

        for i in range(n_w):
            meta_rows.append({
                "cohort": ref.cohort,
                "subject_id": ref.subject_id,
                "recording_id": ref.recording_id,
                "window_start_idx": int(win_starts[i]),
                "y_any_fog": int(y_any[i]),
                "y_StartHesitation": int(y_sub[i, 0]),
                "y_Turn": int(y_sub[i, 1]),
                "y_Walking": int(y_sub[i, 2]),
            })

    if not X_raw_blocks:
        return (
            np.empty((0, 4, target_len), dtype=np.float32),
            np.empty((0, n_tab), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            pd.DataFrame(),
        )

    return (
        np.concatenate(X_raw_blocks, axis=0),
        np.vstack(X_tab_blocks),
        np.concatenate(y_any_blocks, axis=0),
        np.vstack(y_sub_blocks),
        pd.DataFrame(meta_rows),
    )


def _extract_raw_windows_for_subjects(
    subjects: Sequence[str],
    refs_by_subject: Dict[str, List[TLVMCRecordingRef]],
    config: TLVMCDLConfig,
    in_memory_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    target_len = max(16, int(round(config.window_seconds * config.target_sampling_rate_hz)))
    n_tab = len(tlvmc_feature_names())
    Xr_s, Xt_s, y_anys, y_subs, gs, metas = [], [], [], [], [], []
    for subj in subjects:
        for ref in refs_by_subject.get(subj, []):
            df_opt = in_memory_dfs.get(f"{ref.cohort}/{ref.recording_id}") if in_memory_dfs else None
            Xr, Xt, y_r, ys_r, m_r = extract_tlvmc_raw_windows_for_recording(ref, config, df=df_opt)
            if len(y_r) == 0:
                continue
            Xr_s.append(Xr)
            Xt_s.append(Xt)
            y_anys.append(y_r)
            y_subs.append(ys_r)
            gs.append(np.full(len(y_r), ref.subject_id, dtype=object))
            metas.append(m_r)

    if not Xr_s:
        return (
            np.empty((0, 4, target_len), dtype=np.float32),
            np.empty((0, n_tab), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            np.empty((0,), dtype=object),
            pd.DataFrame(),
        )
    return (
        np.concatenate(Xr_s, axis=0),
        np.vstack(Xt_s),
        np.concatenate(y_anys, axis=0),
        np.vstack(y_subs),
        np.concatenate(gs, axis=0),
        pd.concat(metas, ignore_index=True),
    )


class _ResBlock1D(nn.Module):
    """1D Residual block with optional downsampling stride."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class FoGHybridResNet1D(nn.Module):
    """
    Hybrid Multi-Task 1D-ResNet fusing AC-centered temporal waveforms with
    the 33 harmonized time/spectral domain features.
    """

    def __init__(self, in_channels: int = 4, n_tabular: int = 33, num_outputs: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.stage1 = _ResBlock1D(64, 64, stride=2, dropout=0.1)
        self.stage2 = _ResBlock1D(64, 128, stride=2, dropout=0.1)
        self.stage3 = _ResBlock1D(128, 256, stride=2, dropout=0.15)
        self.stage4 = _ResBlock1D(256, 256, stride=2, dropout=0.15)

        self.tab_branch = nn.Sequential(
            nn.Linear(n_tabular, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.fusion_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512 + 64, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x_raw: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_raw)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        cnn_emb = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        tab_emb = self.tab_branch(x_tab)
        return self.fusion_head(torch.cat([cnn_emb, tab_emb], dim=-1))


FoGResNet1D = FoGHybridResNet1D


def _augment_raw_batch(bx: torch.Tensor) -> torch.Tensor:
    """Training-only GPU augmentation: amplitude scaling, lateral AccML flip, mild Gaussian jitter."""
    bsz = bx.size(0)
    # Random amplitude scale in [0.85, 1.15]
    scale = 0.85 + 0.30 * torch.rand((bsz, 1, 1), device=bx.device, dtype=bx.dtype)
    out = bx * scale
    # Random sign flip on lateral AccML (channel 1)
    flip_mask = (torch.rand((bsz, 1), device=bx.device) < 0.5).to(bx.dtype)
    out[:, 1, :] = out[:, 1, :] * (1.0 - 2.0 * flip_mask)
    # Mild additive Gaussian noise
    out = out + 0.02 * torch.randn_like(out)
    return out


def _train_and_predict_hybrid_resnet1d(
    X_raw_tr: np.ndarray,
    X_tab_tr: np.ndarray,
    y_any_tr: np.ndarray,
    y_sub_tr: np.ndarray,
    X_raw_va: np.ndarray,
    X_tab_va: np.ndarray,
    config: TLVMCDLConfig,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """
    Fit channel-wise raw normalization and tabular feature standardization strictly on
    training split, train FoGHybridResNet1D with AMP + training-only augmentation, and
    return `(len(X_raw_va), 4)` predicted probabilities.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Fold-strict normalization for raw waveforms
    ch_mean = X_raw_tr.mean(axis=(0, 2), keepdims=True)
    ch_std = X_raw_tr.std(axis=(0, 2), keepdims=True) + np.float32(1e-6)
    Xr_tr = ((X_raw_tr - ch_mean) / ch_std).astype(np.float32, copy=False)
    Xr_va = ((X_raw_va - ch_mean) / ch_std).astype(np.float32, copy=False)

    # Fold-strict median imputation + standardization for tabular spectral features
    tab_med = np.nanmedian(X_tab_tr, axis=0, keepdims=True)
    tab_med = np.where(np.isfinite(tab_med), tab_med, np.float32(0.0)).astype(np.float32)
    Xt_tr_imp = np.where(np.isfinite(X_tab_tr), X_tab_tr, tab_med)
    Xt_va_imp = np.where(np.isfinite(X_tab_va), X_tab_va, tab_med)
    tab_mean = Xt_tr_imp.mean(axis=0, keepdims=True)
    tab_std = Xt_tr_imp.std(axis=0, keepdims=True) + np.float32(1e-6)
    Xt_tr = ((Xt_tr_imp - tab_mean) / tab_std).astype(np.float32, copy=False)
    Xt_va = ((Xt_va_imp - tab_mean) / tab_std).astype(np.float32, copy=False)

    y_tr_mt = np.column_stack([y_any_tr, y_sub_tr]).astype(np.float32)
    pos_counts = y_tr_mt.sum(axis=0)
    neg_counts = len(y_tr_mt) - pos_counts
    sub_weights = np.where(
        pos_counts[1:] > 0,
        np.minimum(config.max_subtype_pos_weight, neg_counts[1:] / np.maximum(pos_counts[1:], 1.0)),
        1.0,
    )
    pos_weight = torch.tensor(
        [1.0, float(sub_weights[0]), float(sub_weights[1]), float(sub_weights[2])],
        dtype=torch.float32,
        device=device,
    )

    train_ds = TensorDataset(
        torch.from_numpy(Xr_tr), torch.from_numpy(Xt_tr), torch.from_numpy(y_tr_mt)
    )
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(config.batch_size, max(1, len(train_ds))),
        shuffle=True,
        drop_last=(len(train_ds) > config.batch_size),
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )

    model = FoGHybridResNet1D(
        in_channels=4, n_tabular=Xt_tr.shape[1], num_outputs=4
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    use_cuda_amp = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

    for _epoch in range(config.epochs):
        model.train()
        for bx_r, bx_t, by in train_loader:
            bx_r = bx_r.to(device, non_blocking=True)
            bx_t = bx_t.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            if config.augment_train:
                bx_r = _augment_raw_batch(bx_r)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                logits = model(bx_r, bx_t)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

    model.eval()
    val_ds = TensorDataset(torch.from_numpy(Xr_va), torch.from_numpy(Xt_va))
    val_loader = DataLoader(
        val_ds,
        batch_size=max(config.batch_size * 2, 512),
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )
    probs_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for bx_r, bx_t in val_loader:
            bx_r = bx_r.to(device, non_blocking=True)
            bx_t = bx_t.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                logits = model(bx_r, bx_t)
                probs = torch.sigmoid(logits)
            probs_chunks.append(probs.float().cpu().numpy())

    return np.vstack(probs_chunks)


def _evaluate_dl_predictions(
    y_any: np.ndarray,
    y_sub: np.ndarray,
    probs_mt: np.ndarray,
    groups: np.ndarray,
    config: TLVMCDLConfig,
) -> Dict[str, Any]:
    p_any = probs_mt[:, 0]
    p_sub = probs_mt[:, 1:]

    def _f1_05(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0))

    subtype_aps: Dict[str, Any] = {}
    valid_aps: List[float] = []
    for c_idx, ev_name in enumerate(TLVMC_EVENT_COLS):
        if len(np.unique(y_sub[:, c_idx])) == 2:
            ap = float(average_precision_score(y_sub[:, c_idx], p_sub[:, c_idx]))
            subtype_aps[ev_name] = ap
            valid_aps.append(ap)
        else:
            subtype_aps[ev_name] = None

    return {
        "any_fog_auprc_primary": _binary_cluster_bootstrap_ci(
            y_any, p_any, groups, average_precision_score, config.n_bootstraps, config.alpha, config.random_state
        ),
        "any_fog_auroc": _binary_cluster_bootstrap_ci(
            y_any, p_any, groups, roc_auc_score, config.n_bootstraps, config.alpha, config.random_state + 1
        ),
        "any_fog_brier": _binary_cluster_bootstrap_ci(
            y_any, p_any, groups, brier_score_loss, config.n_bootstraps, config.alpha, config.random_state + 2
        ),
        "any_fog_f1_at_0_5": _binary_cluster_bootstrap_ci(
            y_any, p_any, groups, _f1_05, config.n_bootstraps, config.alpha, config.random_state + 3
        ),
        "subtype_auprc": subtype_aps,
        "subtype_mean_ap": float(np.mean(valid_aps)) if valid_aps else float("nan"),
    }


def run_tlvmc_fog_dl_study(
    config: TLVMCDLConfig,
    refs: Optional[Sequence[TLVMCRecordingRef]] = None,
    in_memory_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    inventory_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the GPU-accelerated Hybrid 1D-ResNet + Spectral Features TLVMC study."""
    proto_cfg = TLVMCProtocolConfig(
        data_dir=config.data_dir,
        tdcsfog_sampling_rate_hz=config.tdcsfog_sampling_rate_hz,
        tdcsfog_g_divisor=config.tdcsfog_g_divisor,
        defog_sampling_rate_hz=config.defog_sampling_rate_hz,
        defog_g_divisor=config.defog_g_divisor,
        window_seconds=config.window_seconds,
        step_seconds=config.step_seconds,
        freeze_fraction_threshold=config.freeze_fraction_threshold,
        max_files_per_cohort=config.max_files_per_cohort,
        n_folds=config.n_folds,
        random_state=config.random_state,
    )
    if refs is None:
        refs, inventory_audit = discover_tlvmc_recordings(config.data_dir, proto_cfg)
    elif inventory_audit is None:
        inventory_audit = {
            "data_dir": "in_memory_fixture",
            "n_total_recordings": len(refs),
            "n_total_unique_subjects": len({r.subject_id for r in refs}),
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    logger.info(f"TLVMC Hybrid 1D-ResNet using device={device} ({device_name})")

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
            run_name=f"{config.study_name}_k{len(splits)}_e{config.epochs}_seed{config.random_state}",
            params={**config.model_dump(), "compute_device": device_name},
            tags={"dataset": "kaggle_tlvmc_fog", "model": "hybrid_resnet1d_spectral", "device": device.type},
            dataset_sha256=inventory_audit.get("inventory_sha256"),
            output_dir=out_dir,
        )

    oof_y_any_list: List[np.ndarray] = []
    oof_y_sub_list: List[np.ndarray] = []
    oof_g_list: List[np.ndarray] = []
    oof_probs_list: List[np.ndarray] = []
    pred_frames: List[pd.DataFrame] = []

    try:
        for fold_idx, (tr_subjs, va_subjs) in enumerate(splits):
            if set(tr_subjs).intersection(va_subjs):
                raise AssertionError(f"Participant leakage in TLVMC DL fold {fold_idx}")

            Xr_tr, Xt_tr, y_tr, ys_tr, g_tr, _ = _extract_raw_windows_for_subjects(
                tr_subjs, refs_by_subject, config, in_memory_dfs
            )
            Xr_va, Xt_va, y_va, ys_va, g_va, meta_va = _extract_raw_windows_for_subjects(
                va_subjs, refs_by_subject, config, in_memory_dfs
            )
            if len(y_tr) == 0 or len(y_va) == 0:
                continue
            if set(g_tr.tolist()).intersection(set(g_va.tolist())):
                raise AssertionError(f"Windowed subject overlap in TLVMC DL fold {fold_idx}")

            probs_va = _train_and_predict_hybrid_resnet1d(
                Xr_tr, Xt_tr, y_tr, ys_tr, Xr_va, Xt_va, config,
                seed=config.random_state + fold_idx, device=device,
            )

            oof_y_any_list.append(y_va)
            oof_y_sub_list.append(ys_va)
            oof_g_list.append(g_va)
            oof_probs_list.append(probs_va)

            pf = meta_va.copy()
            pf["model"] = "hybrid_resnet1d_spectral"
            pf["fold"] = fold_idx
            pf["prob_any_fog"] = probs_va[:, 0]
            pf["prob_StartHesitation"] = probs_va[:, 1]
            pf["prob_Turn"] = probs_va[:, 2]
            pf["prob_Walking"] = probs_va[:, 3]
            pred_frames.append(pf)

        y_all = np.concatenate(oof_y_any_list)
        ys_all = np.vstack(oof_y_sub_list)
        g_all = np.concatenate(oof_g_list)
        probs_all = np.vstack(oof_probs_list)

        pooled_metrics = _evaluate_dl_predictions(y_all, ys_all, probs_all, g_all, config)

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

                Xr_s, Xt_s, y_s, ys_s, _, _ = _extract_raw_windows_for_subjects(
                    src_sorted, refs_by_cohort[src_cohort], config, in_memory_dfs
                )
                Xr_d, Xt_d, y_d, ys_d, g_d, _ = _extract_raw_windows_for_subjects(
                    dst_disjoint, refs_by_cohort[dst_cohort], config, in_memory_dfs
                )
                if len(y_s) == 0 or len(y_d) == 0:
                    continue

                p_dst = _train_and_predict_hybrid_resnet1d(
                    Xr_s, Xt_s, y_s, ys_s, Xr_d, Xt_d, config,
                    seed=config.random_state + 100, device=device,
                )
                cross_domain[f"{src_cohort}_to_{dst_cohort}"] = {
                    "train_cohort": src_cohort,
                    "test_cohort": dst_cohort,
                    "n_train_subjects": len(src_sorted),
                    "n_test_subjects_disjoint": len(dst_disjoint),
                    "excluded_shared_subjects": shared,
                    "n_train_windows": int(len(y_s)),
                    "n_test_windows": int(len(y_d)),
                    "metrics": _evaluate_dl_predictions(y_d, ys_d, p_dst, g_d, config),
                }

        protocol_path = out_dir / "frozen_protocol.json"
        protocol_path.write_text(json.dumps(config.model_dump(), indent=2), encoding="utf-8")

        preds_path = out_dir / "per_fold_predictions.csv"
        pd.concat(pred_frames, ignore_index=True).to_csv(preds_path, index=False)

        summary = {
            "stage": "TLVMC_hybrid_resnet1d_gpu",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "compute_device": {"type": device.type, "name": device_name, "amp_enabled": bool(config.use_amp and device.type == "cuda")},
            "cohort_summary": {
                "n_recordings": len(refs),
                "n_unique_subjects": len(refs_by_subject),
                "n_total_windows": int(len(y_all)),
                "n_any_fog_windows": int(y_all.sum()),
                "any_fog_prevalence": float(y_all.mean()),
                "window_shape": [4, int(round(config.window_seconds * config.target_sampling_rate_hz))],
                "n_tabular_features": int(len(tlvmc_feature_names())),
            },
            "pooled_cv_resnet1d": pooled_metrics,
            "cross_domain_transfer": cross_domain,
        }
        summary_path = out_dir / "tlvmc_dl_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        manifest = {
            "manifest_version": "1.0.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline_name": "tlvmc_parkinsons_fog_hybrid_resnet1d_gpu",
            "experiment_run_id": run_id,
            "compute_device": {"type": device.type, "name": device_name},
            "git": _get_git_status(),
            "runtime_environment": {**_get_runtime_environment(), "torch": torch.__version__},
            "dataset": {"inventory_audit": inventory_audit},
            "frozen_protocol": config.model_dump(),
            "validation": {
                "scheme": f"{len(splits)}-fold whole-Subject split BEFORE windowing + cross-domain transfer",
                "fold_assignments_by_subject": fold_assignments,
            },
            "local_artifacts": {
                "frozen_protocol.json": compute_file_sha256(protocol_path),
                "tlvmc_dl_summary.json": compute_file_sha256(summary_path),
                "per_fold_predictions.csv": compute_file_sha256(preds_path),
            },
        }
        manifest_path = out_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if tracker and run_id:
            tracker.log_metrics(
                {
                    "hybrid_resnet1d_any_fog_auprc": pooled_metrics["any_fog_auprc_primary"]["point"],
                    "hybrid_resnet1d_any_fog_auroc": pooled_metrics["any_fog_auroc"]["point"],
                    "hybrid_resnet1d_any_fog_brier": pooled_metrics["any_fog_brier"]["point"],
                    "hybrid_resnet1d_subtype_map": pooled_metrics["subtype_mean_ap"],
                },
                run_id=run_id,
            )
            tracker.log_artifact("tlvmc_dl_summary", summary_path, run_id=run_id)
            tracker.log_artifact("run_manifest", manifest_path, run_id=run_id)
            tracker.end_run(status="COMPLETED", run_id=run_id)

        return {"summary": summary, "manifest": manifest, "output_dir": str(out_dir)}

    except Exception:
        if tracker and run_id:
            tracker.end_run(status="FAILED", run_id=run_id)
        raise
