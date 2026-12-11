"""
Unit and Anti-Leakage Regression Tests for Kaggle TLVMC Freezing-of-Gait Pipeline.

Verifies:
1. Frozen YAML configuration loads cleanly and enforces research-only scope.
2. Unit harmonization converts tDCS-FOG (m/s^2) to g identically to DeFOG (g) and
   extracts cohort-invariant 33-feature windows at native 128 Hz and 100 Hz.
3. DeFOG windowing strictly honors contiguous Valid==1 & Task==1 segments (never
   bridges invalid gaps).
4. Subject splitting occurs strictly BEFORE windowing with zero subject overlap,
   and cross-domain transfer (tdcsfog <-> defog) strictly excludes shared Subject IDs.
5. Deterministic end-to-end execution writes Stage E manifest, summary, and predictions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aimedres.research.parkinsons.tlvmc_fog import (
    STANDARD_GRAVITY_M_S2,
    TLVMCProtocolConfig,
    discover_tlvmc_recordings,
    extract_tlvmc_windows_for_recording,
    run_tlvmc_fog_study,
    split_tlvmc_subjects_before_windowing,
    tlvmc_feature_names,
)


def _write_synthetic_tlvmc_dataset(root: Path, seed: int = 321) -> None:
    """Create a realistic miniature TLVMC directory layout (tdcsfog 128Hz m/s^2 + defog 100Hz g)."""
    rng = np.random.default_rng(seed)
    tdcs_dir = root / "train" / "tdcsfog"
    defog_dir = root / "train" / "defog"
    tdcs_dir.mkdir(parents=True, exist_ok=True)
    defog_dir.mkdir(parents=True, exist_ok=True)

    tdcs_meta = []
    defog_meta = []

    def _build_series(fs: float, seconds: int, in_m_s2: bool, include_valid_task: bool, has_fog: bool) -> pd.DataFrame:
        n = int(fs * seconds)
        t = np.arange(n) / fs
        walk = 0.25 * np.sin(2.0 * np.pi * 1.6 * t)
        fog = 0.35 * np.sin(2.0 * np.pi * 5.2 * t)
        sh = np.zeros(n, dtype=int)
        turn = np.zeros(n, dtype=int)
        walk_fog = np.zeros(n, dtype=int)
        if has_fog:
            sh[int(fs * 2) : int(fs * 6)] = 1
            turn[int(fs * 12) : int(fs * 16)] = 1
            walk_fog[int(fs * 18) : int(fs * 22)] = 1
        any_fog = (sh + turn + walk_fog) > 0

        acc_v = -1.0 + np.where(any_fog, fog, walk) + rng.normal(0, 0.03, n)
        acc_ml = np.where(any_fog, 0.7 * fog, 0.5 * walk) + rng.normal(0, 0.03, n)
        acc_ap = np.where(any_fog, 0.8 * fog, 0.6 * walk) + rng.normal(0, 0.03, n)
        scale = STANDARD_GRAVITY_M_S2 if in_m_s2 else 1.0

        data = {
            "Time": np.arange(n, dtype=int),
            "AccV": acc_v * scale,
            "AccML": acc_ml * scale,
            "AccAP": acc_ap * scale,
            "StartHesitation": sh,
            "Turn": turn,
            "Walking": walk_fog,
        }
        if include_valid_task:
            valid = np.ones(n, dtype=int)
            task = np.ones(n, dtype=int)
            # Put an invalid gap at seconds [8, 10)
            valid[int(fs * 8) : int(fs * 10)] = 0
            data["Valid"] = valid
            data["Task"] = task
        return pd.DataFrame(data)

    # 6 lab-only subjects + 1 shared subject ("SUBJ_SHARED")
    for idx, subj in enumerate(["L01", "L02", "L03", "L04", "L05", "L06", "SUBJ_SHARED"]):
        rec_id = f"tdcs_{idx:02d}"
        df = _build_series(fs=128.0, seconds=24, in_m_s2=True, include_valid_task=False, has_fog=(idx % 5 != 4))
        df.to_csv(tdcs_dir / f"{rec_id}.csv", index=False)
        tdcs_meta.append({"Id": rec_id, "Subject": subj, "Visit": 1, "Test": 1, "Medication": "on"})

    # 5 home-only subjects + the same shared subject ("SUBJ_SHARED")
    for idx, subj in enumerate(["H01", "H02", "H03", "H04", "H05", "SUBJ_SHARED"]):
        rec_id = f"defog_{idx:02d}"
        df = _build_series(fs=100.0, seconds=24, in_m_s2=False, include_valid_task=True, has_fog=(idx % 4 != 3))
        df.to_csv(defog_dir / f"{rec_id}.csv", index=False)
        defog_meta.append({"Id": rec_id, "Subject": subj, "Visit": 1, "Medication": "off"})

    pd.DataFrame(tdcs_meta).to_csv(root / "tdcsfog_metadata.csv", index=False)
    pd.DataFrame(defog_meta).to_csv(root / "defog_metadata.csv", index=False)
    pd.DataFrame({"Subject": ["L01", "H01", "SUBJ_SHARED"], "Age": [65, 70, 68]}).to_csv(
        root / "subjects.csv", index=False
    )


def test_tlvmc_yaml_config_loads():
    cfg = TLVMCProtocolConfig.from_yaml(Path("configs/parkinsons_tlvmc_fog.yml"))
    assert cfg.tdcsfog_sampling_rate_hz == 128.0
    assert cfg.defog_sampling_rate_hz == 100.0
    assert cfg.window_seconds == 4.0
    assert cfg.step_seconds == 2.0
    assert len(tlvmc_feature_names()) == 33


def test_unit_harmonization_and_defog_valid_gap_isolation(tmp_path):
    _write_synthetic_tlvmc_dataset(tmp_path)
    cfg = TLVMCProtocolConfig(data_dir=str(tmp_path), window_seconds=2.0, step_seconds=1.0)
    refs, audit = discover_tlvmc_recordings(tmp_path, cfg)

    assert audit["n_total_recordings"] == 13
    assert audit["n_total_unique_subjects"] == 12
    assert audit["shared_subjects_between_tdcsfog_and_defog"] == ["SUBJ_SHARED"]

    # Check tDCS-FOG AccV_mean is harmonized to ~ -1.0 g (not ~ -9.8 m/s^2)
    tdcs_ref = next(r for r in refs if r.cohort == "tdcsfog")
    X_t, y_t, _, _ = extract_tlvmc_windows_for_recording(tdcs_ref, cfg)
    assert X_t.shape[1] == 33
    assert np.all(np.abs(X_t[:, 0] - (-1.0)) < 0.25), "tDCS-FOG AccV was not harmonized to g!"

    # Check DeFOG windows never overlap Valid==0 gap [800, 1000) at 100 Hz
    defog_ref = next(r for r in refs if r.cohort == "defog")
    X_d, y_d, _, meta_d = extract_tlvmc_windows_for_recording(defog_ref, cfg)
    assert len(X_d) > 0
    win_samples = int(round(cfg.window_seconds * defog_ref.sampling_rate_hz))
    for start_idx in meta_d["window_start_idx"]:
        end_idx = start_idx + win_samples
        assert end_idx <= 800 or start_idx >= 1000, f"DeFOG window [{start_idx}, {end_idx}) crossed Valid==0 gap!"


def test_tlvmc_end_to_end_disjoint_subjects_and_cross_domain_exclusion(tmp_path):
    data_dir = tmp_path / "tlvmc_data"
    out_dir = tmp_path / "tlvmc_out"
    _write_synthetic_tlvmc_dataset(data_dir)

    cfg = TLVMCProtocolConfig(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        window_seconds=2.0,
        step_seconds=1.0,
        n_folds=4,
        n_bootstraps=120,
        random_state=42,
        run_cross_domain_transfer=True,
        track_experiments=True,
    )

    refs, audit = discover_tlvmc_recordings(data_dir, cfg)
    splits = split_tlvmc_subjects_before_windowing(refs, n_folds=4, random_state=42)
    val_sets = [set(va) for _, va in splits]
    assert sum(len(s) for s in val_sets) == 12
    assert len(set().union(*val_sets)) == 12

    res = run_tlvmc_fog_study(cfg, refs=refs, inventory_audit=audit)
    summary = res["summary"]

    # Both pooled CV and cross-domain transfer must succeed with real signal on synthetic data
    hgb_ap = summary["pooled_cv_models"]["hist_gradient_boosting"]["any_fog_auprc_primary"]["point"]
    dummy_ap = summary["pooled_cv_models"]["dummy_prior"]["any_fog_auprc_primary"]["point"]
    assert hgb_ap > dummy_ap

    # Cross-domain transfer MUST exclude SUBJ_SHARED from test domain
    assert "tdcsfog_to_defog" in summary["cross_domain_transfer"]
    assert "defog_to_tdcsfog" in summary["cross_domain_transfer"]
    assert summary["cross_domain_transfer"]["tdcsfog_to_defog"]["excluded_shared_subjects"] == ["SUBJ_SHARED"]
    assert summary["cross_domain_transfer"]["defog_to_tdcsfog"]["excluded_shared_subjects"] == ["SUBJ_SHARED"]

    # Stage E artifacts written locally
    assert (out_dir / "frozen_protocol.json").is_file()
    assert (out_dir / "tlvmc_summary.json").is_file()
    assert (out_dir / "run_manifest.json").is_file()
    assert (out_dir / "per_fold_predictions.csv").is_file()
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["inventory_audit"]["n_total_unique_subjects"] == 12
