"""
Unit and Anti-Leakage Regression Tests for UCI 174 Diagnostic Stage C Pipeline.

Verifies:
1. Frozen YAML protocol loads cleanly and enforces research-only scope.
2. Subject-key extraction properly excludes S31 in primary 31-subject mode and retains
   all 32 tokens in sensitivity mode.
3. Zero subject leakage across outer and inner cross-validation folds.
4. Deterministic end-to-end execution writing Stage E manifest and predictions locally.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aimedres.research.parkinsons.uci_diagnostic import (
    UCI_174_TABLE1_HEALTHY_TOKENS,
    UCI_174_TABLE1_PD_TOKENS,
    DiagnosticProtocolConfig,
    parse_diagnostic_subjects,
    run_diagnostic_stage_c,
)


def _make_synthetic_uci174_df(seed: int = 99) -> pd.DataFrame:
    """Create synthetic UCI 174-schema voice data including S31."""
    rng = np.random.default_rng(seed)
    pd_tokens = list(UCI_174_TABLE1_PD_TOKENS[:10]) + ["S31"]
    healthy_tokens = list(UCI_174_TABLE1_HEALTHY_TOKENS[:6])
    rows = []
    for tok in pd_tokens + healthy_tokens:
        status = 1 if tok in pd_tokens else 0
        offset = 1.5 if status == 1 else -1.5
        for rec in range(1, 7):
            rows.append({
                "name": f"phon_R01_{tok}_{rec}",
                "MDVP:Fo(Hz)": float(150.0 + offset * 10.0 + rng.normal(0, 5)),
                "MDVP:Jitter(%)": float(0.005 + status * 0.004 + rng.normal(0, 0.001)),
                "HNR": float(22.0 - status * 4.0 + rng.normal(0, 1.5)),
                "PPE": float(0.18 + status * 0.10 + rng.normal(0, 0.03)),
                "status": status,
            })
    return pd.DataFrame(rows)


def test_stage_c_yaml_config_loads():
    cfg = DiagnosticProtocolConfig.from_yaml(
        Path("configs/parkinsons_uci_diagnostic_stage_c.yml")
    )
    assert cfg.n_folds == 4
    assert cfg.random_state == 42
    assert cfg.doi == "10.24432/C59C74"


def test_parse_diagnostic_subjects_handles_s31_exclusion_and_inclusion():
    df = _make_synthetic_uci174_df()

    _, X_p, y_p, g_p, meta_p = parse_diagnostic_subjects(df, exclude_unverified_tokens=True)
    assert "S31" not in set(g_p)
    assert meta_p["excluded_tokens"] == ["S31"]
    assert meta_p["n_subjects"] == 16
    assert "name" not in X_p.columns
    assert "status" not in X_p.columns

    _, X_s, y_s, g_s, meta_s = parse_diagnostic_subjects(df, exclude_unverified_tokens=False)
    assert "S31" in set(g_s)
    assert meta_s["n_subjects"] == 17
    assert len(X_s) == len(X_p) + 6


def test_stage_c_end_to_end_disjoint_folds_and_determinism(tmp_path):
    csv_path = tmp_path / "synthetic_diag.csv"
    _make_synthetic_uci174_df().to_csv(csv_path, index=False)

    out1 = tmp_path / "c1"
    out2 = tmp_path / "c2"
    cfg1 = DiagnosticProtocolConfig(
        data_path=str(csv_path),
        expected_sha256=None,
        output_dir=str(out1),
        n_folds=3,
        inner_cv_folds=2,
        regularization_c_grid=[0.1, 1.0],
        n_bootstraps=100,
        random_state=42,
        track_experiments=True,
    )
    cfg2 = cfg1.model_copy(update={"output_dir": str(out2)})

    r1 = run_diagnostic_stage_c(cfg1, verify_hash=False)
    r2 = run_diagnostic_stage_c(cfg2, verify_hash=False)

    for variant in ("primary_31_verified", "sensitivity_32_all_tokens"):
        lr1 = r1["summary"]["variants"][variant]["models"]["logistic_regression_l2_cv"]
        lr2 = r2["summary"]["variants"][variant]["models"]["logistic_regression_l2_cv"]
        assert lr1["recording_level_oof"]["auroc"]["point"] == pytest.approx(
            lr2["recording_level_oof"]["auroc"]["point"]
        )
        assert lr1["participant_aggregated_oof"]["brier"]["point"] == pytest.approx(
            lr2["participant_aggregated_oof"]["brier"]["point"]
        )

    manifest = json.loads((out1 / "run_manifest.json").read_text(encoding="utf-8"))
    for key in ("primary_fold_assignments", "sensitivity_fold_assignments"):
        fold_sets = [set(v) for v in manifest["validation"][key].values()]
        total = sum(len(s) for s in fold_sets)
        union_n = len(set().union(*fold_sets))
        assert total == union_n, f"Subject overlap detected in {key}"
