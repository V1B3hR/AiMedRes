"""
Unit and Anti-Leakage Regression Tests for PhysioNet gaitpdb Pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aimedres.research.parkinsons.physionet_gaitpdb import (
    GaitPDBProtocolConfig,
    discover_gaitpdb_recordings,
    extract_gaitpdb_windows_for_walk,
    run_gaitpdb_study,
)


def _write_synthetic_gaitpdb_dir(root: Path, seed: int = 55) -> None:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    fs = 100.0
    n = int(fs * 12)  # 12 seconds per walk
    t = np.arange(n) / fs

    demo_lines = [
        "ID\tStudy\tGroup\tSubjnum\tGender\tAge\tHeight\tWeight\tHoehnYahr\tUPDRS\tUPDRSM\tTUAG\t"
    ]
    for study, s_idx in [("Ga", 0), ("Ju", 1), ("Si", 2)]:
        for g_code, tag in [(1, "Pt"), (2, "Co")]:
            for num in range(1, 5):
                sid = f"{study}{tag}{num:02d}"
                updrsm = f"{15 + num * 3}" if g_code == 1 else "NaN"
                hy = "2.5" if g_code == 1 else "NaN"
                demo_lines.append(
                    f"{sid}\t{study}\t{g_code}\t{num}\t1\t65\t1.70\t70\t{hy}\t30\t{updrsm}\t10.0\t\t"
                )
                for w in (1, 2):
                    # PD has slightly higher 3-8 Hz tremor/variability and asymmetry
                    freq = 1.3 if g_code == 2 else 1.1
                    l_wave = 350.0 * np.maximum(0.0, np.sin(2 * np.pi * freq * t))
                    r_wave = 350.0 * np.maximum(0.0, -np.sin(2 * np.pi * freq * t))
                    if g_code == 1:
                        l_wave += 35.0 * np.sin(2 * np.pi * 5.0 * t)
                        r_wave *= 0.85  # asymmetry
                    sensors_l = np.tile((l_wave / 8.0)[:, None], (1, 8)) + rng.normal(0, 3.0, (n, 8))
                    sensors_r = np.tile((r_wave / 8.0)[:, None], (1, 8)) + rng.normal(0, 3.0, (n, 8))
                    arr = np.column_stack([
                        t,
                        sensors_l,
                        sensors_r,
                        sensors_l.sum(axis=1),
                        sensors_r.sum(axis=1),
                    ])
                    np.savetxt(root / f"{sid}_{w:02d}.txt", arr, fmt="%.4f")

    (root / "demographics.txt").write_text("\n".join(demo_lines) + "\n", encoding="utf-8")


def test_gaitpdb_yaml_config_loads():
    cfg = GaitPDBProtocolConfig.from_yaml(Path("configs/parkinsons_physionet_gaitpdb.yml"))
    assert cfg.sampling_rate_hz == 100.0
    assert cfg.n_folds == 5
    assert cfg.run_loso_across_studies is True


def test_gaitpdb_end_to_end_disjoint_folds_and_loso(tmp_path):
    data_dir = tmp_path / "gaitpdb_data"
    out_dir = tmp_path / "gaitpdb_out"
    _write_synthetic_gaitpdb_dir(data_dir)

    cfg = GaitPDBProtocolConfig(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        window_seconds=4.0,
        step_seconds=2.0,
        n_folds=3,
        dl_epochs=3,
        dl_batch_size=32,
        n_bootstraps=100,
        random_state=42,
        track_experiments=True,
    )
    refs, audit = discover_gaitpdb_recordings(data_dir, verify_sha256=False)
    assert audit["n_unique_subjects"] == 24
    assert audit["n_walks"] == 48

    ft, xr, yw = extract_gaitpdb_windows_for_walk(refs[0], cfg)
    assert ft.shape[1] == 28
    assert xr.shape[1:] == (18, 400)
    assert len(yw) == len(ft)

    res = run_gaitpdb_study(cfg, refs=refs, inventory_audit=audit)
    s = res["summary"]
    assert s["pooled_cv_pd_vs_control"]["hist_gradient_boosting"]["participant_aggregated_oof"]["auroc"]["point"] > 0.7
    assert s["pooled_cv_pd_vs_control"]["hybrid_resnet1d_vgrf"]["participant_aggregated_oof"]["auroc"]["point"] > 0.7
    assert set(s["loso_external_validation"].keys()) == {"held_out_Ga", "held_out_Ju", "held_out_Si"}
    assert s["pd_updrsm_regression"]["n_pd_subjects_with_updrsm"] == 12

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    fold_sets = [set(v) for v in manifest["validation"]["fold_assignments_by_subject"].values()]
    assert sum(len(fs) for fs in fold_sets) == 24
    assert len(set().union(*fold_sets)) == 24
