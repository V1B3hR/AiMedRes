#!/usr/bin/env python3
"""
Leakage-Safe PhysioNet Gait in Parkinson's Disease (gaitpdb v1.0.0) Runner.

Modes:
- `--mode check`: Verifies local `data/real_world/physionet_gaitpdb/` and SHA256SUMS.txt.
- `--mode train`: Runs 5-fold whole-participant CV (classical + GPU Hybrid 1D-ResNet),
  Leave-One-Study-Out across Ga/Ju/Si, and exploratory PD UPDRSM regression.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from aimedres.research.parkinsons.physionet_gaitpdb import (
    GaitPDBProtocolConfig,
    discover_gaitpdb_recordings,
    run_gaitpdb_study,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check or train on PhysioNet gaitpdb.")
    parser.add_argument("--mode", choices=["check", "train"], default="check")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs" / "parkinsons_physionet_gaitpdb.yml",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = GaitPDBProtocolConfig.from_yaml(args.config)
    updates = {}
    if args.data_dir is not None:
        updates["data_dir"] = str(args.data_dir)
    if args.output_dir is not None:
        updates["output_dir"] = str(args.output_dir)
    if updates:
        config = config.model_copy(update=updates)

    refs, audit = discover_gaitpdb_recordings(config.data_dir, verify_sha256=True)
    if args.mode == "check":
        print(json.dumps(audit, indent=2))
        return 0

    res = run_gaitpdb_study(config, refs=refs, inventory_audit=audit)
    s = res["summary"]
    cs = s["cohort_summary"]
    print("\n================================================================================")
    print(f"  PHYSIONET GAITPDB ({s['compute_device']['name']}) — PD VS CONTROL (SUBJECT CV)")
    print("================================================================================")
    print(
        f"Subjects: {cs['n_unique_subjects']} ({cs['n_pd_subjects']} PD, {cs['n_control_subjects']} Ctrl) | "
        f"Walks: {cs['n_walks']} | Windows: {cs['n_total_windows']}\n"
    )
    for m_name, m in s["pooled_cv_pd_vs_control"].items():
        sub = m["participant_aggregated_oof"]
        win = m["window_level_oof"]
        print(
            f"  {m_name:24s} | Subj AUROC: {sub['auroc']['point']:.3f} [{sub['auroc']['ci_low']:.3f}, {sub['auroc']['ci_high']:.3f}] "
            f"| Subj AUPRC: {sub['auprc']['point']:.3f} | Brier: {sub['brier']['point']:.3f} | Win AUROC: {win['auroc']['point']:.3f}"
        )

    if s["loso_external_validation"]:
        print("\n--- LEAVE-ONE-STUDY-OUT EXTERNAL VALIDATION (Ga / Ju / Si) ---")
        for sk, sv in s["loso_external_validation"].items():
            print(f"  {sk} (n_subj={sv['n_val_subjects']}, windows={sv['n_val_windows']}):")
            for m_name, m in sv["models"].items():
                sub = m["participant_aggregated_oof"]
                print(
                    f"    {m_name:24s} | Subj AUROC: {sub['auroc']['point']:.3f} [{sub['auroc']['ci_low']:.3f}, {sub['auroc']['ci_high']:.3f}] "
                    f"| Subj AUPRC: {sub['auprc']['point']:.3f} | Brier: {sub['brier']['point']:.3f}"
                )

    if s["pd_updrsm_regression"]:
        ur = s["pd_updrsm_regression"]
        print(f"\n--- EXPLORATORY PD UPDRSM REGRESSION (n={ur['n_pd_subjects_with_updrsm']}) ---")
        for m_name, m in ur["models"].items():
            print(
                f"  {m_name:24s} | MAE: {m['oof_mae']['point']:.3f} [{m['oof_mae']['ci_low']:.3f}, {m['oof_mae']['ci_high']:.3f}] "
                f"| RMSE: {m['oof_rmse']['point']:.3f} | R2: {m['oof_r2']['point']:+.3f}"
            )

    print(f"\nOutputs saved locally to: {Path(res['output_dir']).resolve()}")
    print("================================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
