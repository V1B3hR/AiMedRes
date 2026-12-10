"""
Unit and Anti-Leakage Regression Tests for UCI 189 Parkinson's Telemonitoring
Stage A/B/E Pipeline (docs/PARKINSONS_DATA_TRAINING_PLAN.md).

Verifies:
1. Frozen YAML protocol loads cleanly and rejects overlapping temporal windows.
2. Forbidden columns (UPDRS, test_time, subject#, recording counts) never enter X.
3. Strict temporal causality: perturbing acoustic features AFTER the index window
   leaves the participant predictor matrix X bit-for-bit identical.
4. Whole-participant disjoint cross-validation folds and deterministic reruns.
5. Cluster bootstrap resamples whole participants rather than individual rows.
6. End-to-end Stage B execution writes frozen protocol, manifest, fold predictions,
   and experiment tracking outputs locally.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.metrics import mean_absolute_error

from aimedres.research.parkinsons.uci_telemonitoring import (
    ACOUSTIC_FEATURE_COLUMNS,
    TelemonitoringProtocolConfig,
    build_participant_progression_table,
    participant_cluster_bootstrap_ci,
    run_telemonitoring_stage_b,
)


def _make_synthetic_telemonitoring_df(n_subjects: int = 20, seed: int = 123) -> pd.DataFrame:
    """Create a synthetic longitudinal dataset matching the UCI 189 schema."""
    rng = np.random.default_rng(seed)
    rows = []
    for subj in range(1, n_subjects + 1):
        age = int(rng.integers(45, 80))
        sex = int(rng.integers(0, 2))
        base_motor = float(rng.uniform(10.0, 30.0))
        true_slope = float(rng.normal(0.02, 0.03))
        base_acoustic = rng.uniform(0.01, 1.0, size=len(ACOUSTIC_FEATURE_COLUMNS))

        # Index sessions (days 2, 12, 22) and follow-up sessions (days 155, 175)
        for day in (2.0, 12.0, 22.0, 90.0, 155.0, 175.0):
            motor = base_motor + true_slope * day
            rec = {
                "subject#": subj,
                "age": age,
                "sex": sex,
                "test_time": day,
                "motor_UPDRS": motor,
                "total_UPDRS": motor + 8.0,
            }
            for i, col in enumerate(ACOUSTIC_FEATURE_COLUMNS):
                rec[col] = float(base_acoustic[i] + rng.normal(0.0, 0.05))
            rows.append(rec)
    return pd.DataFrame(rows)


def test_frozen_yaml_config_loads_and_validates():
    cfg = TelemonitoringProtocolConfig.from_yaml(
        Path("configs/parkinsons_uci_telemonitoring_stage_b.yml")
    )
    assert cfg.index_window_min_days == -5.0
    assert cfg.index_window_max_days == 30.0
    assert cfg.followup_window_min_days == 150.0
    assert cfg.followup_window_max_days == 220.0
    assert cfg.n_folds == 5
    assert cfg.random_state == 42


def test_overlapping_temporal_windows_rejected():
    with pytest.raises(ValidationError):
        TelemonitoringProtocolConfig(
            index_window_min_days=0.0,
            index_window_max_days=100.0,
            followup_window_min_days=90.0,
            followup_window_max_days=180.0,
        )


def test_no_forbidden_columns_and_zero_future_feature_leakage():
    df = _make_synthetic_telemonitoring_df(n_subjects=15)
    cfg = TelemonitoringProtocolConfig(expected_sha256=None)

    table1, X1, y1, groups1, summary1 = build_participant_progression_table(df, cfg)

    assert len(table1) == 15
    assert len(X1) == 15
    assert len(np.unique(groups1)) == 15
    assert summary1["n_excluded_participants"] == 0

    for col in X1.columns:
        low = col.lower()
        assert "updrs" not in low
        assert "test_time" not in low
        assert "subject" not in low
        assert "followup" not in low
        assert "delta" not in low

    # Perturb ALL acoustic features after index_window_max_days — X must not change at all
    df_perturbed = df.copy()
    future_mask = df_perturbed["test_time"] > cfg.index_window_max_days
    for col in ACOUSTIC_FEATURE_COLUMNS:
        df_perturbed.loc[future_mask, col] = 99999.0

    _, X2, y2, _, _ = build_participant_progression_table(df_perturbed, cfg)
    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_series_equal(y1, y2)


def test_cluster_bootstrap_resamples_participants_not_rows():
    # Two participants, 50 repeated rows each: participant 1 has error 0.0, participant 2 has error 10.0.
    # Under cluster bootstrap (2 clusters), resample MAEs can only be {0.0, 5.0, 10.0} -> CI spans [0, 10].
    # A broken row-level bootstrap on 100 rows would produce a falsely tight CI around ~[3.5, 6.5].
    groups = np.array([1] * 50 + [2] * 50)
    y_true = np.zeros(100)
    y_pred = np.array([0.0] * 50 + [10.0] * 50)

    res = participant_cluster_bootstrap_ci(
        y_true, y_pred, groups, mean_absolute_error, n_bootstraps=500, alpha=0.05, random_state=42
    )
    assert res["point"] == pytest.approx(5.0)
    assert res["ci_low"] == pytest.approx(0.0)
    assert res["ci_high"] == pytest.approx(10.0)


def test_stage_b_end_to_end_deterministic_and_writes_manifest(tmp_path):
    csv_path = tmp_path / "synthetic_tm.csv"
    df = _make_synthetic_telemonitoring_df(n_subjects=20, seed=7)
    df.to_csv(csv_path, index=False)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    cfg1 = TelemonitoringProtocolConfig(
        data_path=str(csv_path),
        expected_sha256=None,
        output_dir=str(out1),
        n_folds=4,
        n_bootstraps=200,
        random_state=42,
        track_experiments=True,
    )
    cfg2 = cfg1.model_copy(update={"output_dir": str(out2)})

    r1 = run_telemonitoring_stage_b(cfg1, verify_hash=False)
    r2 = run_telemonitoring_stage_b(cfg2, verify_hash=False)

    # Exact determinism across repeated runs
    for model_name in ("dummy_mean", "dummy_median", "ridge_cv", "elastic_net_cv", "random_forest_secondary"):
        assert model_name in r1["summary"]["models"]
        assert r1["summary"]["models"][model_name]["oof_mae"]["point"] == pytest.approx(
            r2["summary"]["models"][model_name]["oof_mae"]["point"]
        )
        assert r1["summary"]["models"][model_name]["oof_rmse"]["point"] == pytest.approx(
            r2["summary"]["models"][model_name]["oof_rmse"]["point"]
        )

    # Verify required Stage E artifacts exist and folds are disjoint
    assert (out1 / "frozen_protocol.json").is_file()
    assert (out1 / "stage_b_summary.json").is_file()
    assert (out1 / "run_manifest.json").is_file()
    assert (out1 / "per_fold_predictions.csv").is_file()
    assert (out1 / "experiments.db").is_file()

    manifest = json.loads((out1 / "run_manifest.json").read_text(encoding="utf-8"))
    fold_sets = [set(v) for v in manifest["validation"]["fold_assignments_by_subject"].values()]
    assert sum(len(s) for s in fold_sets) == 20
    assert len(set().union(*fold_sets)) == 20


def test_legacy_train_parkinsons_recognizes_subject_hash_group_column():
    """Verify audit fix: ParkinsonsTrainingPipeline detects 'subject#' as participant groups."""
    from aimedres.training.train_parkinsons import ParkinsonsTrainingPipeline

    df = pd.DataFrame({
        "subject#": [1, 1, 2, 2, 3, 3],
        "age": [60, 60, 65, 65, 70, 70],
        "Jitter(%)": [0.005, 0.006, 0.004, 0.005, 0.009, 0.008],
        "status": [0, 0, 1, 1, 1, 1],
    })
    pipe = ParkinsonsTrainingPipeline()
    pipe.data = df
    pipe.preprocess_data(target_column="status")

    assert pipe.groups is not None
    assert list(pipe.groups) == [1, 1, 2, 2, 3, 3]
    assert "subject#" not in pipe.X_raw.columns

