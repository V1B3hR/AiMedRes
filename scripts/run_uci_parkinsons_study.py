#!/usr/bin/env python3
"""
UCI Parkinson's Data Audit & Leakage-Safe Stages A–E Runner.

Implements the full plan in docs/PARKINSONS_DATA_TRAINING_PLAN.md:
- `--stage audit`   : Stage A reproducible descriptive data audit (zero modeling).
- `--stage stage_b` : Stage B UCI 189 Telemonitoring participant-level future progression.
- `--stage stage_c` : Stage C UCI 174 Diagnostic voice classification (31 verified + 32 sensitivity).
- `--stage stage_d` : Stage D UCI 245 Daphnet wearable Freezing-of-Gait event detection.
- `--stage train`   : Alias for Stage A + Stage B (backward compatibility).
- `--stage all`     : Runs Stage A, B, C, and D sequentially with Stage E manifests.

Research and methodological learning use ONLY — not clinical validation.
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

from aimedres.research.parkinsons.uci_daphnet import (
    DaphnetProtocolConfig,
    run_daphnet_stage_d,
)
from aimedres.research.parkinsons.uci_diagnostic import (
    DiagnosticProtocolConfig,
    run_diagnostic_stage_c,
)
from aimedres.research.parkinsons.uci_telemonitoring import (
    TelemonitoringProtocolConfig,
    audit_uci_datasets,
    run_telemonitoring_stage_b,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("UCI_PARKINSONS_STUDY")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run leakage-safe Stages A–E on local UCI Parkinson's datasets."
    )
    parser.add_argument(
        "--stage",
        choices=["audit", "train", "stage_b", "stage_c", "stage_d", "all"],
        default="audit",
        help="Stage to run ('train' is an alias for 'stage_b').",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config override for single-stage runs.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_REPO_ROOT / "data" / "real_world",
        help="Local git-ignored directory containing UCI files for Stage A audit.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional local git-ignored output directory override for single-stage runs.",
    )
    return parser


def _run_stage_a(data_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Running Stage A reproducible descriptive audit (no modeling)...")
    audit = audit_uci_datasets(data_dir=data_dir)
    audit_path = out_dir / "stage_a_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info(f"Saved Stage A audit to {audit_path}")
    return audit


def _run_stage_b(config_path: Path, output_override: Path | None) -> None:
    config = TelemonitoringProtocolConfig.from_yaml(config_path)
    if output_override is not None:
        config = config.model_copy(update={"output_dir": str(output_override)})
    result = run_telemonitoring_stage_b(config)
    summary = result["summary"]
    print("\n=== STAGE B: UCI 189 TELEMONITORING (PARTICIPANT-LEVEL FUTURE PROGRESSION) ===")
    for name, m in summary["models"].items():
        mae = m["oof_mae"]
        rmse = m["oof_rmse"]
        r2 = m["oof_r2_secondary"]
        print(
            f"  {name:24s} | MAE: {mae['point']:.3f} [{mae['ci_low']:.3f}, {mae['ci_high']:.3f}] | "
            f"RMSE: {rmse['point']:.3f} [{rmse['ci_low']:.3f}, {rmse['ci_high']:.3f}] | R2: {r2['point']:+.3f}"
        )


def _run_stage_c(config_path: Path, output_override: Path | None) -> None:
    config = DiagnosticProtocolConfig.from_yaml(config_path)
    if output_override is not None:
        config = config.model_copy(update={"output_dir": str(output_override)})
    result = run_diagnostic_stage_c(config)
    print("\n=== STAGE C: UCI 174 DIAGNOSTIC VOICE CLASSIFICATION (SEPARATE EXERCISE) ===")
    for v_name, v_data in result["summary"]["variants"].items():
        print(f"  Variant: {v_name} (subjects={v_data['cohort']['n_subjects']}, rows={v_data['cohort']['n_rows']})")
        for m_name, m in v_data["models"].items():
            rec = m["recording_level_oof"]
            sub = m["participant_aggregated_oof"]
            print(
                f"    {m_name:26s} | Rec AUROC: {rec['auroc']['point']:.3f} [{rec['auroc']['ci_low']:.3f}, {rec['auroc']['ci_high']:.3f}] "
                f"| Subj AUROC: {sub['auroc']['point']:.3f} [{sub['auroc']['ci_low']:.3f}, {sub['auroc']['ci_high']:.3f}] "
                f"| Subj Brier: {sub['brier']['point']:.3f}"
            )


def _run_stage_d(config_path: Path, output_override: Path | None) -> None:
    config = DaphnetProtocolConfig.from_yaml(config_path)
    if output_override is not None:
        config = config.model_copy(update={"output_dir": str(output_override)})
    result = run_daphnet_stage_d(config)
    cs = result["summary"]["cohort_summary"]
    print(
        f"\n=== STAGE D: UCI 245 DAPHNET FREEZING OF GAIT "
        f"(n_subj={cs['n_participants']}, windows={cs['n_total_windows']}, freeze={cs['freeze_window_prevalence']*100:.1f}%) ==="
    )
    for m_name, m in result["summary"]["models"].items():
        ap = m["oof_auprc_primary"]
        auc = m["oof_auroc"]
        br = m["oof_brier"]
        f1 = m["oof_f1_at_0_5"]
        print(
            f"  {m_name:24s} | AUPRC: {ap['point']:.3f} [{ap['ci_low']:.3f}, {ap['ci_high']:.3f}] | "
            f"AUROC: {auc['point']:.3f} [{auc['ci_low']:.3f}, {auc['ci_high']:.3f}] | "
            f"Brier: {br['point']:.3f} | F1@0.5: {f1['point']:.3f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_b = _REPO_ROOT / "configs" / "parkinsons_uci_telemonitoring_stage_b.yml"
    cfg_c = _REPO_ROOT / "configs" / "parkinsons_uci_diagnostic_stage_c.yml"
    cfg_d = _REPO_ROOT / "configs" / "parkinsons_uci_daphnet_stage_d.yml"

    if args.stage == "audit":
        out = args.output_dir or (_REPO_ROOT / "results" / "uci_parkinsons_telemonitoring_stage_b")
        audit = _run_stage_a(args.data_dir, out)
        print(json.dumps(audit, indent=2))
        return 0

    if args.stage in ("train", "stage_b"):
        cfg_path = args.config or cfg_b
        out = args.output_dir or Path(TelemonitoringProtocolConfig.from_yaml(cfg_path).output_dir)
        _run_stage_a(args.data_dir, out)
        _run_stage_b(cfg_path, args.output_dir)
        return 0

    if args.stage == "stage_c":
        _run_stage_c(args.config or cfg_c, args.output_dir)
        return 0

    if args.stage == "stage_d":
        _run_stage_d(args.config or cfg_d, args.output_dir)
        return 0

    if args.stage == "all":
        _run_stage_a(args.data_dir, _REPO_ROOT / "results" / "uci_parkinsons_telemonitoring_stage_b")
        _run_stage_b(cfg_b, None)
        _run_stage_c(cfg_c, None)
        _run_stage_d(cfg_d, None)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
