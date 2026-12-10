"""
Unit and Anti-Leakage Regression Tests for GPU-Accelerated TLVMC 1D-ResNet Pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aimedres.research.parkinsons.tlvmc_fog import discover_tlvmc_recordings
from aimedres.research.parkinsons.tlvmc_fog_dl import (
    TLVMCDLConfig,
    extract_tlvmc_raw_windows_for_recording,
    run_tlvmc_fog_dl_study,
)
from tests.unit.test_tlvmc_fog_pipeline import _write_synthetic_tlvmc_dataset


def test_raw_window_resampling_and_defog_gap_isolation(tmp_path):
    _write_synthetic_tlvmc_dataset(tmp_path)
    cfg = TLVMCDLConfig(
        data_dir=str(tmp_path),
        window_seconds=2.0,
        step_seconds=1.0,
        target_sampling_rate_hz=100.0,
    )
    from aimedres.research.parkinsons.tlvmc_fog import TLVMCProtocolConfig

    refs, _ = discover_tlvmc_recordings(
        tmp_path, TLVMCProtocolConfig(data_dir=str(tmp_path))
    )

    tdcs_ref = next(r for r in refs if r.cohort == "tdcsfog")
    X_t, Xt_t, _, _, _ = extract_tlvmc_raw_windows_for_recording(tdcs_ref, cfg)
    assert X_t.shape[1:] == (4, 200)
    assert Xt_t.shape[1] == 33
    assert X_t.dtype == np.float32
    # AC-centered raw signal has ~0 mean per window
    assert abs(float(X_t[:, 0, :].mean())) < 1e-4
    # Harmonized tabular AccV_mean is around -1.0 g
    assert abs(float(Xt_t[:, 0].mean()) - (-1.0)) < 0.25

    defog_ref = next(r for r in refs if r.cohort == "defog")
    X_d, Xt_d, _, _, meta_d = extract_tlvmc_raw_windows_for_recording(defog_ref, cfg)
    assert X_d.shape[1:] == (4, 200)
    assert Xt_d.shape[1] == 33
    for start_idx in meta_d["window_start_idx"]:
        end_idx = start_idx + 200
        assert end_idx <= 800 or start_idx >= 1000


def test_tlvmc_dl_end_to_end_deterministic_and_disjoint(tmp_path):
    data_dir = tmp_path / "tlvmc_data"
    out_dir = tmp_path / "tlvmc_dl_out"
    _write_synthetic_tlvmc_dataset(data_dir)

    cfg = TLVMCDLConfig(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        window_seconds=2.0,
        step_seconds=1.0,
        n_folds=3,
        epochs=3,
        batch_size=32,
        n_bootstraps=100,
        random_state=42,
        track_experiments=True,
    )
    res = run_tlvmc_fog_dl_study(cfg)
    s = res["summary"]
    assert s["pooled_cv_resnet1d"]["any_fog_auprc_primary"]["point"] > 0.5
    assert "tdcsfog_to_defog" in s["cross_domain_transfer"]
    assert s["cross_domain_transfer"]["tdcsfog_to_defog"]["excluded_shared_subjects"] == ["SUBJ_SHARED"]
    assert (out_dir / "tlvmc_dl_summary.json").is_file()
    assert (out_dir / "run_manifest.json").is_file()
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["validation"]["fold_assignments_by_subject"]) == 3
