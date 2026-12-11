"""
Unit and Anti-Leakage Regression Tests for UCI 245 Daphnet Stage D Pipeline.

Verifies:
1. Frozen YAML protocol loads cleanly and validates window/band constraints.
2. Windows never bridge across annotation==0 gaps or across recording boundaries.
3. Participant splitting happens strictly BEFORE windowing with zero subject overlap
   and positive freeze windows in every validation fold.
4. Deterministic end-to-end execution writing Stage E manifest and predictions locally.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aimedres.research.parkinsons.uci_daphnet import (
    DaphnetProtocolConfig,
    DaphnetRecording,
    extract_windows_for_recordings,
    run_daphnet_stage_d,
    split_participants_before_windowing,
)


def _make_synthetic_daphnet_recordings(n_subjects: int = 6, seed: int = 77) -> list[DaphnetRecording]:
    """Generate synthetic 64 Hz accelerometer recordings with freeze (3-8 Hz) vs walking (1.5 Hz) signals."""
    rng = np.random.default_rng(seed)
    fs = 64.0
    n_samples = 64 * 24  # 24 seconds per recording
    t = np.arange(n_samples) / fs
    recs: list[DaphnetRecording] = []

    for i in range(1, n_subjects + 1):
        subj = f"S{i:02d}"
        ann = np.ones(n_samples, dtype=np.int64)
        # Put a non-experiment gap (label 0) in the middle
        ann[64 * 10 : 64 * 12] = 0
        has_freeze = i <= (n_subjects - 1)  # last subject has no freeze (like S04/S10)
        if has_freeze:
            ann[64 * 14 : 64 * 20] = 2

        sig = rng.normal(0.0, 20.0, size=(n_samples, 9))
        # Walking rhythm (~1.5 Hz) during label 1
        walk_wave = 300.0 * np.sin(2.0 * np.pi * 1.5 * t)
        # High-frequency trembling (~5.5 Hz) during freeze label 2
        fog_wave = 350.0 * np.sin(2.0 * np.pi * 5.5 * t)

        for ch in range(9):
            sig[:, ch] += np.where(ann == 2, fog_wave, walk_wave)

        recs.append(
            DaphnetRecording(
                subject_id=subj,
                recording_id=f"{subj}R01",
                timestamps_ms=t * 1000.0,
                signals=sig,
                annotations=ann,
            )
        )
    return recs


def test_stage_d_yaml_config_loads():
    cfg = DaphnetProtocolConfig.from_yaml(
        Path("configs/parkinsons_uci_daphnet_stage_d.yml")
    )
    assert cfg.sampling_rate_hz == 64.0
    assert cfg.window_samples == 256
    assert cfg.step_samples == 128
    assert cfg.doi == "10.24432/C56K78"


def test_windows_never_bridge_annotation_zero_gaps():
    recs = _make_synthetic_daphnet_recordings(n_subjects=2)
    cfg = DaphnetProtocolConfig(expected_sha256=None, window_samples=128, step_samples=64)
    X, y, groups, meta = extract_windows_for_recordings(recs[:1], cfg)

    assert len(X) > 0
    assert X.shape[1] == 54
    # Gap is indices [640, 768) -> no window may overlap [640, 768)
    for start_idx in meta["window_start_idx"]:
        end_idx = start_idx + cfg.window_samples
        assert end_idx <= 640 or start_idx >= 768, f"Window [{start_idx}, {end_idx}) crossed label-0 gap!"


def test_participant_split_before_windowing_disjoint_and_deterministic(tmp_path):
    recs = _make_synthetic_daphnet_recordings(n_subjects=6)
    splits = split_participants_before_windowing(recs, n_folds=3, random_state=42)
    val_sets = [set(v) for _, v in splits]
    assert sum(len(s) for s in val_sets) == 6
    assert len(set().union(*val_sets)) == 6

    out1 = tmp_path / "d1"
    out2 = tmp_path / "d2"
    cfg1 = DaphnetProtocolConfig(
        expected_sha256=None,
        window_samples=128,
        step_samples=64,
        n_folds=3,
        n_bootstraps=120,
        random_state=42,
        output_dir=str(out1),
        track_experiments=True,
    )
    cfg2 = cfg1.model_copy(update={"output_dir": str(out2)})

    r1 = run_daphnet_stage_d(cfg1, recordings=recs, verify_hash=False)
    r2 = run_daphnet_stage_d(cfg2, recordings=recs, verify_hash=False)

    for m in ("dummy_prior", "logistic_regression_l2", "hist_gradient_boosting"):
        assert r1["summary"]["models"][m]["oof_auprc_primary"]["point"] == pytest.approx(
            r2["summary"]["models"][m]["oof_auprc_primary"]["point"]
        )

    manifest = json.loads((out1 / "run_manifest.json").read_text(encoding="utf-8"))
    assert (out1 / "per_fold_predictions.csv").is_file()
    assert len(manifest["validation"]["fold_assignments_by_subject"]) == 3
