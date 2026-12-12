"""
Leakage-Safe PhysioNet Gait in Parkinson's Disease (gaitpdb v1.0.0) Pipeline.

Covers 306 vertical ground reaction force (VGRF) walking recordings across 165
walk-matched participants (93 PD, 72 Controls) from three independent studies
(Ga: dual-tasking, Ju: RAS, Si: treadmill):
1. Subject-grouped 5-fold CV for PD vs Control (classical biomechanical VGRF
   features + GPU-accelerated PyTorch 1D-ResNet on 18-channel VGRF windows),
   evaluating both recording-window and participant-aggregated OOF AUROC, AUPRC,
   Brier, and balanced accuracy with participant-level cluster bootstrap 95% CIs.
2. Leave-One-Study-Out (LOSO) external validation across Ga, Ju, and Si.
3. Exploratory PD motor severity regression (UPDRSM on the 91 PD participants
   with non-null UPDRSM) comparing RidgeCV and shallow RandomForestRegressor against
   a no-skill mean baseline (MAE/RMSE/R2).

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
import torch
import torch.nn as nn
import yaml
from pydantic import BaseModel, Field
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ..tracking import LocalExperimentTracker
from .manifest import compute_file_sha256
from .uci_diagnostic import _binary_cluster_bootstrap_ci
from .uci_telemonitoring import (
    _get_git_status,
    _get_runtime_environment,
    participant_cluster_bootstrap_ci,
)

logger = logging.getLogger(__name__)

# Sensor coordinates from PhysioNet gaitpdb format.txt
_LEFT_X = np.array([-500, -700, -300, -700, -300, -700, -300, -500], dtype=np.float64)
_LEFT_Y = np.array([-800, -400, -400, 0, 0, 400, 400, 800], dtype=np.float64)
_RIGHT_X = np.array([500, 700, 300, 700, 300, 700, 300, 500], dtype=np.float64)
_RIGHT_Y = np.array([-800, -400, -400, 0, 0, 400, 400, 800], dtype=np.float64)


@dataclass(frozen=True)
class GaitPDBWalkRef:
    """Metadata pointer to a single PhysioNet gaitpdb walk file."""

    subject_id: str
    walk_id: str
    study: str  # "Ga", "Ju", "Si"
    label_pd: int  # 1 = PD, 0 = Control
    txt_path: Path
    updrsm: Optional[float] = None
    hoehn_yahr: Optional[float] = None
    age: Optional[float] = None
    gender: Optional[float] = None


class GaitPDBProtocolConfig(BaseModel):
    """Frozen protocol configuration for PhysioNet gaitpdb study."""

    study_name: str = Field(default="physionet-gaitpdb-vgrf-study")
    intended_use: str = Field(
        default=(
            "Research and methodological learning exercise only; multi-cohort VGRF gait "
            "analysis, not clinical validation."
        )
    )
    data_dir: str = Field(default="data/real_world/physionet_gaitpdb")
    output_dir: str = Field(default="results/physionet_gaitpdb")

    sampling_rate_hz: float = Field(default=100.0, gt=0.0)
    window_seconds: float = Field(default=4.0, gt=0.5)
    step_seconds: float = Field(default=2.0, gt=0.1)
    locomotor_band_hz: Tuple[float, float] = Field(default=(0.5, 3.0))
    tremor_freeze_band_hz: Tuple[float, float] = Field(default=(3.0, 8.0))

    run_loso_across_studies: bool = Field(default=True)
    run_gpu_resnet1d: bool = Field(default=True)
    run_updrsm_regression: bool = Field(default=True)

    n_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = Field(default=42, ge=0)
    n_bootstraps: int = Field(default=1000, ge=100)
    alpha: float = Field(default=0.05, gt=0.0, le=0.5)

    dl_epochs: int = Field(default=15, ge=1)
    dl_batch_size: int = Field(default=256, ge=8)
    dl_learning_rate: float = Field(default=1e-3, gt=0.0)

    track_experiments: bool = Field(default=True)
    experiment_name: str = Field(default="physionet_gaitpdb")

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "GaitPDBProtocolConfig":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {yaml_path}")
        study = raw.get("study", {})
        dataset = raw.get("dataset", {})
        protocol = raw.get("protocol", {})
        validation = raw.get("validation", {})
        output = raw.get("output", {})
        return cls(
            study_name=study.get("name", "physionet-gaitpdb-vgrf-study"),
            intended_use=study.get("intended_use", "Research use only"),
            data_dir=dataset.get("local_dir", "data/real_world/physionet_gaitpdb"),
            output_dir=output.get("directory", "results/physionet_gaitpdb"),
            sampling_rate_hz=float(protocol.get("sampling_rate_hz", 100.0)),
            window_seconds=float(protocol.get("window_seconds", 4.0)),
            step_seconds=float(protocol.get("step_seconds", 2.0)),
            locomotor_band_hz=tuple(float(x) for x in protocol.get("locomotor_band_hz", [0.5, 3.0])),  # type: ignore[arg-type]
            tremor_freeze_band_hz=tuple(float(x) for x in protocol.get("tremor_freeze_band_hz", [3.0, 8.0])),  # type: ignore[arg-type]
            run_loso_across_studies=bool(protocol.get("run_loso_across_studies", True)),
            run_gpu_resnet1d=bool(protocol.get("run_gpu_resnet1d", True)),
            run_updrsm_regression=bool(protocol.get("run_updrsm_regression", True)),
            n_folds=int(validation.get("n_folds", 5)),
            random_state=int(validation.get("random_state", 42)),
            n_bootstraps=int(validation.get("n_bootstraps", 1000)),
            alpha=float(validation.get("alpha", 0.05)),
            dl_epochs=int(validation.get("dl_epochs", 15)),
            dl_batch_size=int(validation.get("dl_batch_size", 256)),
            dl_learning_rate=float(validation.get("dl_learning_rate", 1e-3)),
            track_experiments=bool(output.get("track_experiments", True)),
            experiment_name=output.get("experiment_name", "physionet_gaitpdb"),
        )


def parse_gaitpdb_demographics(demo_path: Union[str, Path]) -> pd.DataFrame:
    """Parse PhysioNet `demographics.txt` cleanly (handling irregular trailing tabs)."""
    raw_lines = [
        ln.rstrip("\r\n").rstrip("\t")
        for ln in Path(demo_path).read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    if not raw_lines:
        raise ValueError(f"Empty demographics file: {demo_path}")
    hdr = raw_lines[0].split("\t")
    rows = []
    for ln in raw_lines[1:]:
        parts = ln.split("\t")
        if len(parts) < len(hdr):
            parts += [""] * (len(hdr) - len(parts))
        rows.append(parts[: len(hdr)])
    df = pd.DataFrame(rows, columns=hdr)
    for col in ("Group", "Gender", "Age", "Height", "Weight", "HoehnYahr", "UPDRS", "UPDRSM", "TUAG"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def discover_gaitpdb_recordings(
    data_dir: Union[str, Path],
    verify_sha256: bool = True,
) -> Tuple[List[GaitPDBWalkRef], Dict[str, Any]]:
    """Discover all gaitpdb walk `.txt` files, join demographics, and optionally verify SHA256SUMS."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"PhysioNet gaitpdb directory not found: {root}")

    demo_path = root / "demographics.txt"
    if not demo_path.is_file():
        raise FileNotFoundError(f"Missing demographics.txt in {root}")
    demo = parse_gaitpdb_demographics(demo_path)
    demo_map = demo.set_index("ID").to_dict(orient="index")

    sums_path = root / "SHA256SUMS.txt"
    sha_verified_count = 0
    if verify_sha256 and sums_path.is_file():
        expected_map: Dict[str, str] = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                sha, rel = line.split(None, 1)
                expected_map[rel] = sha
        for rel, exp_sha in expected_map.items():
            fp = root / rel
            if fp.is_file():
                actual = compute_file_sha256(fp)
                if actual != exp_sha:
                    raise ValueError(f"SHA-256 mismatch for {fp}: {actual} != {exp_sha}")
                sha_verified_count += 1

    walk_files = sorted(
        p for p in root.glob("*.txt")
        if p.stem not in ("format", "demographics", "SHA256SUMS")
        and ("Co" in p.stem or "Pt" in p.stem)
    )
    if not walk_files:
        raise FileNotFoundError(f"No walk *.txt files found in {root}")

    refs: List[GaitPDBWalkRef] = []
    for wp in walk_files:
        walk_id = wp.stem
        subj_id = walk_id.rsplit("_", 1)[0]
        study = subj_id[:2]
        label_pd = 1 if "Pt" in subj_id else 0
        drow = demo_map.get(subj_id, {})
        if "Group" in drow and pd.notna(drow["Group"]):
            label_pd = 1 if int(drow["Group"]) == 1 else 0
        refs.append(
            GaitPDBWalkRef(
                subject_id=subj_id,
                walk_id=walk_id,
                study=study,
                label_pd=label_pd,
                txt_path=wp,
                updrsm=float(drow["UPDRSM"]) if pd.notna(drow.get("UPDRSM")) else None,
                hoehn_yahr=float(drow["HoehnYahr"]) if pd.notna(drow.get("HoehnYahr")) else None,
                age=float(drow["Age"]) if pd.notna(drow.get("Age")) else None,
                gender=float(drow["Gender"]) if pd.notna(drow.get("Gender")) else None,
            )
        )

    subjs = sorted({r.subject_id for r in refs})
    pd_subjs = sorted({r.subject_id for r in refs if r.label_pd == 1})
    ctrl_subjs = sorted({r.subject_id for r in refs if r.label_pd == 0})
    studies = sorted({r.study for r in refs})

    audit = {
        "data_dir": str(root),
        "n_walks": len(refs),
        "n_unique_subjects": len(subjs),
        "n_pd_subjects": len(pd_subjs),
        "n_control_subjects": len(ctrl_subjs),
        "studies": studies,
        "sha256_verified_files": sha_verified_count,
        "sha256sums_file_hash": compute_file_sha256(sums_path) if sums_path.is_file() else None,
    }
    return refs, audit


def gaitpdb_feature_names() -> List[str]:
    """28 biomechanical VGRF gait features extracted per 4-second window."""
    return [
        "left_total_mean",
        "left_total_std",
        "left_total_iqr",
        "right_total_mean",
        "right_total_std",
        "right_total_iqr",
        "lr_mean_asymmetry",
        "lr_std_asymmetry",
        "lr_total_corr",
        "left_heel_to_toe_ratio",
        "right_heel_to_toe_ratio",
        "left_cop_x_std",
        "left_cop_y_std",
        "right_cop_x_std",
        "right_cop_y_std",
        "left_locomotor_power",
        "left_tremor_freeze_power",
        "left_freeze_index",
        "left_dominant_freq_hz",
        "right_locomotor_power",
        "right_tremor_freeze_power",
        "right_freeze_index",
        "right_dominant_freq_hz",
        "bilateral_sum_std",
        "bilateral_sum_loco_power",
        "bilateral_sum_freeze_power",
        "left_stance_fraction",
        "right_stance_fraction",
    ]


def extract_gaitpdb_windows_for_walk(
    ref: GaitPDBWalkRef,
    config: GaitPDBProtocolConfig,
    arr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract both 28 biomechanical VGRF features `(n_w, 28)` and raw 18-channel
    VGRF windows `(n_w, 18, win)` (cols 1..18: 8 left + 8 right + 2 totals) from a walk.
    """
    if arr is None:
        arr = np.loadtxt(ref.txt_path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 19:
        raise ValueError(f"Unexpected gaitpdb array shape {arr.shape} in {ref.walk_id}")

    win = max(16, int(round(config.window_seconds * config.sampling_rate_hz)))
    step = max(1, int(round(config.step_seconds * config.sampling_rate_hz)))
    if len(arr) < win:
        return (
            np.empty((0, len(gaitpdb_feature_names())), dtype=np.float32),
            np.empty((0, 18, win), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    win_starts = np.arange(0, len(arr) - win + 1, step, dtype=int)
    n_w = len(win_starts)
    offsets = win_starts[:, None] + np.arange(win)[None, :]

    vgrf = arr[:, 1:19]  # 18 channels: L1..L8 (0..7), R1..R8 (8..15), L_tot (16), R_tot (17)
    w_all = vgrf[offsets]  # (n_w, win, 18)

    left_sens = w_all[:, :, 0:8]
    right_sens = w_all[:, :, 8:16]
    l_tot = w_all[:, :, 16]
    r_tot = w_all[:, :, 17]
    bi_tot = l_tot + r_tot

    l_mean = l_tot.mean(axis=1)
    l_std = l_tot.std(axis=1)
    l_iqr = np.percentile(l_tot, 75.0, axis=1) - np.percentile(l_tot, 25.0, axis=1)
    r_mean = r_tot.mean(axis=1)
    r_std = r_tot.std(axis=1)
    r_iqr = np.percentile(r_tot, 75.0, axis=1) - np.percentile(r_tot, 25.0, axis=1)

    lr_mean_asym = np.abs(l_mean - r_mean) / (l_mean + r_mean + 1e-6)
    lr_std_asym = np.abs(l_std - r_std) / (l_std + r_std + 1e-6)

    # Vectorized Pearson correlation between l_tot and r_tot
    lc = l_tot - l_mean[:, None]
    rc = r_tot - r_mean[:, None]
    den = np.sqrt(np.sum(lc ** 2, axis=1) * np.sum(rc ** 2, axis=1))
    lr_corr = np.where(den > 1e-12, np.sum(lc * rc, axis=1) / np.maximum(den, 1e-12), 0.0)

    # Heel (sensors 0,1) vs Toe (sensors 6,7) force ratio
    l_heel = left_sens[:, :, 0:2].sum(axis=2).mean(axis=1)
    l_toe = left_sens[:, :, 6:8].sum(axis=2).mean(axis=1)
    r_heel = right_sens[:, :, 0:2].sum(axis=2).mean(axis=1)
    r_toe = right_sens[:, :, 6:8].sum(axis=2).mean(axis=1)
    l_ht = l_heel / (l_toe + 1.0)
    r_ht = r_heel / (r_toe + 1.0)

    # Center of pressure (COP) proxy X/Y std
    l_sum_s = np.maximum(left_sens.sum(axis=2), 1.0)
    r_sum_s = np.maximum(right_sens.sum(axis=2), 1.0)
    l_cop_x_std = (np.sum(left_sens * _LEFT_X[None, None, :], axis=2) / l_sum_s).std(axis=1)
    l_cop_y_std = (np.sum(left_sens * _LEFT_Y[None, None, :], axis=2) / l_sum_s).std(axis=1)
    r_cop_x_std = (np.sum(right_sens * _RIGHT_X[None, None, :], axis=2) / r_sum_s).std(axis=1)
    r_cop_y_std = (np.sum(right_sens * _RIGHT_Y[None, None, :], axis=2) / r_sum_s).std(axis=1)

    # Spectral features on AC-centered total forces
    freqs = np.fft.rfftfreq(win, d=1.0 / config.sampling_rate_hz)
    loco_mask = (freqs >= config.locomotor_band_hz[0]) & (freqs <= config.locomotor_band_hz[1])
    frz_mask = (freqs >= config.tremor_freeze_band_hz[0]) & (freqs <= config.tremor_freeze_band_hz[1])
    valid_f_mask = freqs >= 0.3

    def _spec_stats(sig_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sp = np.abs(np.fft.rfft(sig_c, axis=1)) ** 2 / float(win)
        lp = sp[:, loco_mask].mean(axis=1)
        fp = sp[:, frz_mask].mean(axis=1)
        fi = fp / (lp + 1e-6)
        sp_sub = sp[:, valid_f_mask]
        dom_f = freqs[valid_f_mask][np.argmax(sp_sub, axis=1)]
        return lp, fp, fi, dom_f

    l_lp, l_fp, l_fi, l_df = _spec_stats(lc)
    r_lp, r_fp, r_fi, r_df = _spec_stats(rc)
    bi_c = bi_tot - bi_tot.mean(axis=1, keepdims=True)
    bi_std = bi_tot.std(axis=1)
    bi_lp, bi_fp, _, _ = _spec_stats(bi_c)

    l_stance = (l_tot > 20.0).mean(axis=1)
    r_stance = (r_tot > 20.0).mean(axis=1)

    feats = np.column_stack([
        l_mean, l_std, l_iqr, r_mean, r_std, r_iqr,
        lr_mean_asym, lr_std_asym, lr_corr,
        l_ht, r_ht,
        l_cop_x_std, l_cop_y_std, r_cop_x_std, r_cop_y_std,
        l_lp, l_fp, l_fi, l_df,
        r_lp, r_fp, r_fi, r_df,
        bi_std, bi_lp, bi_fp,
        l_stance, r_stance,
    ]).astype(np.float32)

    X_raw = w_all.transpose(0, 2, 1).astype(np.float32)
    y = np.full(n_w, ref.label_pd, dtype=np.int64)
    return feats, X_raw, y


class _VGRFResBlock1D(nn.Module):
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
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class GaitVGRFHybridResNet1D(nn.Module):
    """Hybrid 1D-ResNet fusing 18-channel VGRF time-series with 28 biomechanical features."""

    def __init__(self, in_channels: int = 18, n_tabular: int = 28):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 48, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
        )
        self.stage1 = _VGRFResBlock1D(48, 48, stride=2, dropout=0.1)
        self.stage2 = _VGRFResBlock1D(48, 96, stride=2, dropout=0.1)
        self.stage3 = _VGRFResBlock1D(96, 192, stride=2, dropout=0.15)
        self.tab_branch = nn.Sequential(
            nn.Linear(n_tabular, 48),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(384 + 48, 96),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(96, 1),
        )

    def forward(self, x_raw: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        h = self.stage3(self.stage2(self.stage1(self.stem(x_raw))))
        emb = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        tab = self.tab_branch(x_tab)
        return self.head(torch.cat([emb, tab], dim=-1)).squeeze(-1)


def _train_predict_vgrf_hybrid(
    Xr_tr: np.ndarray,
    Xt_tr: np.ndarray,
    y_tr: np.ndarray,
    Xr_va: np.ndarray,
    Xt_va: np.ndarray,
    config: GaitPDBProtocolConfig,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Fold-strict channel & tabular normalization
    ch_mean = Xr_tr.mean(axis=(0, 2), keepdims=True)
    ch_std = Xr_tr.std(axis=(0, 2), keepdims=True) + np.float32(1e-6)
    Xr_tr_n = ((Xr_tr - ch_mean) / ch_std).astype(np.float32, copy=False)
    Xr_va_n = ((Xr_va - ch_mean) / ch_std).astype(np.float32, copy=False)

    t_med = np.nanmedian(Xt_tr, axis=0, keepdims=True)
    t_med = np.where(np.isfinite(t_med), t_med, np.float32(0.0)).astype(np.float32)
    Xt_tr_i = np.where(np.isfinite(Xt_tr), Xt_tr, t_med)
    Xt_va_i = np.where(np.isfinite(Xt_va), Xt_va, t_med)
    t_mean = Xt_tr_i.mean(axis=0, keepdims=True)
    t_std = Xt_tr_i.std(axis=0, keepdims=True) + np.float32(1e-6)
    Xt_tr_n = ((Xt_tr_i - t_mean) / t_std).astype(np.float32, copy=False)
    Xt_va_n = ((Xt_va_i - t_mean) / t_std).astype(np.float32, copy=False)

    train_ds = TensorDataset(
        torch.from_numpy(Xr_tr_n),
        torch.from_numpy(Xt_tr_n),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(config.dl_batch_size, max(1, len(train_ds))),
        shuffle=True,
        drop_last=(len(train_ds) > config.dl_batch_size),
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )

    model = GaitVGRFHybridResNet1D(in_channels=18, n_tabular=Xt_tr_n.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.dl_learning_rate, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.dl_epochs)
    use_amp = bool(device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for _ in range(config.dl_epochs):
        model.train()
        for bx_r, bx_t, by in train_loader:
            bx_r = bx_r.to(device, non_blocking=True)
            bx_t = bx_t.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(bx_r, bx_t), by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

    model.eval()
    val_ds = TensorDataset(torch.from_numpy(Xr_va_n), torch.from_numpy(Xt_va_n))
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, pin_memory=(device.type == "cuda"))
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for bx_r, bx_t in val_loader:
            bx_r = bx_r.to(device, non_blocking=True)
            bx_t = bx_t.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = torch.sigmoid(model(bx_r, bx_t))
            chunks.append(probs.float().cpu().numpy())
    return np.concatenate(chunks)


def _evaluate_pd_predictions(
    y_win: np.ndarray,
    probs_win: np.ndarray,
    groups_win: np.ndarray,
    config: GaitPDBProtocolConfig,
) -> Dict[str, Any]:
    def _bacc(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(balanced_accuracy_score(yt, (yp >= 0.5).astype(int)))

    agg = (
        pd.DataFrame({"subject_id": groups_win, "y_true": y_win, "y_prob": probs_win})
        .groupby("subject_id", sort=True, as_index=False)
        .agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))
    )
    sy = agg["y_true"].to_numpy(dtype=int)
    sp = agg["y_prob"].to_numpy(dtype=float)
    sg = agg["subject_id"].to_numpy()

    return {
        "window_level_oof": {
            "auroc": _binary_cluster_bootstrap_ci(y_win, probs_win, groups_win, roc_auc_score, config.n_bootstraps, config.alpha, config.random_state),
            "auprc": _binary_cluster_bootstrap_ci(y_win, probs_win, groups_win, average_precision_score, config.n_bootstraps, config.alpha, config.random_state + 1),
            "brier": _binary_cluster_bootstrap_ci(y_win, probs_win, groups_win, brier_score_loss, config.n_bootstraps, config.alpha, config.random_state + 2),
            "balanced_accuracy": _binary_cluster_bootstrap_ci(y_win, probs_win, groups_win, _bacc, config.n_bootstraps, config.alpha, config.random_state + 3),
        },
        "participant_aggregated_oof": {
            "auroc": _binary_cluster_bootstrap_ci(sy, sp, sg, roc_auc_score, config.n_bootstraps, config.alpha, config.random_state + 4),
            "auprc": _binary_cluster_bootstrap_ci(sy, sp, sg, average_precision_score, config.n_bootstraps, config.alpha, config.random_state + 5),
            "brier": _binary_cluster_bootstrap_ci(sy, sp, sg, brier_score_loss, config.n_bootstraps, config.alpha, config.random_state + 6),
            "balanced_accuracy": _binary_cluster_bootstrap_ci(sy, sp, sg, _bacc, config.n_bootstraps, config.alpha, config.random_state + 7),
        },
    }


def run_gaitpdb_study(
    config: GaitPDBProtocolConfig,
    refs: Optional[Sequence[GaitPDBWalkRef]] = None,
    in_memory_walks: Optional[Dict[str, np.ndarray]] = None,
    inventory_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute the full leakage-safe PhysioNet gaitpdb study:
    1. Pooled 5-fold whole-participant CV (classical + GPU Hybrid 1D-ResNet).
    2. Leave-One-Study-Out (LOSO) external validation across Ga, Ju, Si.
    3. Exploratory participant-level UPDRSM regression on PD participants.
    """
    if refs is None:
        refs, inventory_audit = discover_gaitpdb_recordings(config.data_dir, verify_sha256=True)
    elif inventory_audit is None:
        inventory_audit = {"n_walks": len(refs), "n_unique_subjects": len({r.subject_id for r in refs})}

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (config.run_gpu_resnet1d and torch.cuda.is_available()) else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    # Extract all windows once per walk (strictly stateless per-window features)
    X_tab_list, X_raw_list, y_list, g_list, study_list = [], [], [], [], []
    subj_meta: Dict[str, GaitPDBWalkRef] = {}
    for ref in refs:
        subj_meta.setdefault(ref.subject_id, ref)
        arr_opt = in_memory_walks.get(ref.walk_id) if in_memory_walks else None
        ft, xr, yw = extract_gaitpdb_windows_for_walk(ref, config, arr=arr_opt)
        if len(yw) == 0:
            continue
        X_tab_list.append(ft)
        X_raw_list.append(xr)
        y_list.append(yw)
        g_list.append(np.full(len(yw), ref.subject_id, dtype=object))
        study_list.append(np.full(len(yw), ref.study, dtype=object))

    X_tab = np.vstack(X_tab_list)
    X_raw = np.concatenate(X_raw_list, axis=0)
    y_all = np.concatenate(y_list)
    g_all = np.concatenate(g_list)
    s_all = np.concatenate(study_list)

    tracker: Optional[LocalExperimentTracker] = None
    run_id: Optional[str] = None
    if config.track_experiments:
        tracker = LocalExperimentTracker(
            db_path=out_dir / "experiments.db",
            experiment_name=config.experiment_name,
        )
        run_id = tracker.start_run(
            run_name=f"{config.study_name}_k{config.n_folds}_seed{config.random_state}",
            params={**config.model_dump(), "compute_device": device_name},
            tags={"dataset": "physionet_gaitpdb", "device": device.type},
            dataset_sha256=inventory_audit.get("sha256sums_file_hash"),
            output_dir=out_dir,
        )

    try:
        # 1. Pooled 5-fold whole-participant CV
        cv = StratifiedGroupKFold(n_splits=config.n_folds, shuffle=True, random_state=config.random_state)
        splits = list(cv.split(X_tab, y_all, groups=g_all))
        fold_assignments: Dict[str, List[str]] = {}
        for fold_idx, (tr_i, va_i) in enumerate(splits):
            if set(g_all[tr_i]).intersection(set(g_all[va_i])):
                raise AssertionError(f"Subject leakage detected in gaitpdb fold {fold_idx}")
            fold_assignments[f"fold_{fold_idx}"] = sorted(set(g_all[va_i].tolist()))

        classical_builders: Dict[str, Callable[[], Any]] = {
            "dummy_prior": lambda: DummyClassifier(strategy="prior"),
            "logistic_regression_l2": lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=config.random_state)),
            ]),
            "hist_gradient_boosting": lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", HistGradientBoostingClassifier(
                    max_depth=4, max_iter=150, learning_rate=0.05, min_samples_leaf=25, random_state=config.random_state
                )),
            ]),
        }
        oof_probs: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=float) for m in classical_builders}
        for m_name, builder in classical_builders.items():
            for tr_i, va_i in splits:
                est = builder()
                est.fit(X_tab[tr_i], y_all[tr_i])
                oof_probs[m_name][va_i] = est.predict_proba(X_tab[va_i])[:, 1]

        if config.run_gpu_resnet1d:
            oof_dl = np.zeros(len(y_all), dtype=float)
            for fold_idx, (tr_i, va_i) in enumerate(splits):
                oof_dl[va_i] = _train_predict_vgrf_hybrid(
                    X_raw[tr_i], X_tab[tr_i], y_all[tr_i],
                    X_raw[va_i], X_tab[va_i],
                    config, seed=config.random_state + fold_idx, device=device,
                )
            oof_probs["hybrid_resnet1d_vgrf"] = oof_dl

        pooled_summary = {
            m_name: _evaluate_pd_predictions(y_all, probs, g_all, config)
            for m_name, probs in oof_probs.items()
        }

        # 2. Leave-One-Study-Out (LOSO) across Ga, Ju, Si
        loso_summary: Dict[str, Any] = {}
        unique_studies = sorted(set(s_all.tolist()))
        if config.run_loso_across_studies and len(unique_studies) >= 2:
            for held_out in unique_studies:
                tr_mask = s_all != held_out
                va_mask = s_all == held_out
                if set(g_all[tr_mask]).intersection(set(g_all[va_mask])):
                    raise AssertionError(f"Subject overlap in LOSO study {held_out}")
                if len(np.unique(y_all[va_mask])) < 2:
                    continue
                study_models: Dict[str, Any] = {}
                for m_name, builder in classical_builders.items():
                    est = builder()
                    est.fit(X_tab[tr_mask], y_all[tr_mask])
                    p = est.predict_proba(X_tab[va_mask])[:, 1]
                    study_models[m_name] = _evaluate_pd_predictions(y_all[va_mask], p, g_all[va_mask], config)
                if config.run_gpu_resnet1d:
                    p_dl = _train_predict_vgrf_hybrid(
                        X_raw[tr_mask], X_tab[tr_mask], y_all[tr_mask],
                        X_raw[va_mask], X_tab[va_mask],
                        config, seed=config.random_state + 200, device=device,
                    )
                    study_models["hybrid_resnet1d_vgrf"] = _evaluate_pd_predictions(
                        y_all[va_mask], p_dl, g_all[va_mask], config
                    )
                loso_summary[f"held_out_{held_out}"] = {
                    "n_val_subjects": int(len(np.unique(g_all[va_mask]))),
                    "n_val_windows": int(va_mask.sum()),
                    "models": study_models,
                }

        # 3. Exploratory UPDRSM motor severity regression (participant-level on PD subjects)
        updrsm_summary: Dict[str, Any] = {}
        if config.run_updrsm_regression:
            tab_df = pd.DataFrame(X_tab, columns=gaitpdb_feature_names())
            tab_df["subject_id"] = g_all
            subj_tab = tab_df.groupby("subject_id", sort=True).mean()
            pd_rows = []
            for sid, feat_row in subj_tab.iterrows():
                ref = subj_meta[str(sid)]
                if ref.label_pd == 1 and ref.updrsm is not None:
                    pd_rows.append((str(sid), ref.updrsm, feat_row.to_numpy(dtype=float)))
            if len(pd_rows) >= max(10, config.n_folds):
                pd_ids = np.array([r[0] for r in pd_rows])
                pd_y = np.array([r[1] for r in pd_rows], dtype=float)
                pd_X = np.vstack([r[2] for r in pd_rows])
                kf = KFold(n_splits=config.n_folds, shuffle=True, random_state=config.random_state)
                reg_models = {
                    "dummy_mean": DummyRegressor(strategy="mean"),
                    "ridge_cv": RidgeCV(alphas=np.logspace(-2, 4, 25), scoring="neg_mean_absolute_error"),
                    "random_forest_secondary": RandomForestRegressor(
                        n_estimators=200, max_depth=3, min_samples_leaf=3, random_state=config.random_state
                    ),
                }
                reg_res: Dict[str, Any] = {}
                for r_name, r_est in reg_models.items():
                    oof_r = np.zeros(len(pd_y), dtype=float)
                    for tr_i, va_i in kf.split(pd_X, pd_y):
                        pipe = Pipeline([
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                            ("reg", r_est),
                        ])
                        pipe.fit(pd_X[tr_i], pd_y[tr_i])
                        oof_r[va_i] = pipe.predict(pd_X[va_i])
                    reg_res[r_name] = {
                        "oof_mae": participant_cluster_bootstrap_ci(pd_y, oof_r, pd_ids, mean_absolute_error, config.n_bootstraps, config.alpha, config.random_state),
                        "oof_rmse": participant_cluster_bootstrap_ci(pd_y, oof_r, pd_ids, root_mean_squared_error, config.n_bootstraps, config.alpha, config.random_state + 1),
                        "oof_r2": participant_cluster_bootstrap_ci(pd_y, oof_r, pd_ids, r2_score, config.n_bootstraps, config.alpha, config.random_state + 2),
                    }
                updrsm_summary = {
                    "n_pd_subjects_with_updrsm": int(len(pd_y)),
                    "updrsm_mean": float(pd_y.mean()),
                    "updrsm_std": float(pd_y.std(ddof=1)),
                    "models": reg_res,
                }

        protocol_path = out_dir / "frozen_protocol.json"
        protocol_path.write_text(json.dumps(config.model_dump(), indent=2), encoding="utf-8")

        summary = {
            "stage": "PhysioNet_gaitpdb_vgrf_study",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "compute_device": {"type": device.type, "name": device_name},
            "cohort_summary": {
                **inventory_audit,
                "n_total_windows": int(len(y_all)),
                "window_pd_prevalence": float(y_all.mean()),
            },
            "pooled_cv_pd_vs_control": pooled_summary,
            "loso_external_validation": loso_summary,
            "pd_updrsm_regression": updrsm_summary,
        }
        summary_path = out_dir / "gaitpdb_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        manifest = {
            "manifest_version": "1.0.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline_name": "physionet_gaitpdb_vgrf_study",
            "experiment_run_id": run_id,
            "compute_device": {"type": device.type, "name": device_name},
            "git": _get_git_status(),
            "runtime_environment": {**_get_runtime_environment(), "torch": torch.__version__},
            "dataset": inventory_audit,
            "frozen_protocol": config.model_dump(),
            "validation": {"fold_assignments_by_subject": fold_assignments},
            "local_artifacts": {
                "frozen_protocol.json": compute_file_sha256(protocol_path),
                "gaitpdb_summary.json": compute_file_sha256(summary_path),
            },
        }
        manifest_path = out_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if tracker and run_id:
            for m_name, m_res in pooled_summary.items():
                p_agg = m_res["participant_aggregated_oof"]
                tracker.log_metrics(
                    {
                        f"{m_name}_subj_auroc": p_agg["auroc"]["point"],
                        f"{m_name}_subj_auprc": p_agg["auprc"]["point"],
                        f"{m_name}_subj_brier": p_agg["brier"]["point"],
                    },
                    run_id=run_id,
                )
            tracker.log_artifact("gaitpdb_summary", summary_path, run_id=run_id)
            tracker.log_artifact("run_manifest", manifest_path, run_id=run_id)
            tracker.end_run(status="COMPLETED", run_id=run_id)

        return {"summary": summary, "manifest": manifest, "output_dir": str(out_dir)}

    except Exception:
        if tracker and run_id:
            tracker.end_run(status="FAILED", run_id=run_id)
        raise
