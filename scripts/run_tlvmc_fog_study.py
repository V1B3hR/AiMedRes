#!/usr/bin/env python3
"""
Leakage-Safe Kaggle TLVMC Parkinson's Freezing of Gait Study Runner.

Modes:
- `--mode check`: Verifies local git-ignored dataset directory (`data/real_world/tlvmc_fog/`)
  and prints cohort/subject/file counts (or step-by-step Kaggle setup instructions if absent).
- `--mode train`: Runs 5-fold whole-Subject split-before-windowing CV + lab<->home cross-domain
  generalization + Stage E manifest and LocalExperimentTracker lineage.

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

from aimedres.research.parkinsons.tlvmc_fog import (
    TLVMCProtocolConfig,
    discover_tlvmc_recordings,
    run_tlvmc_fog_study,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("TLVMC_FOG_STUDY")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check or train the leakage-safe Kaggle TLVMC Freezing-of-Gait pipeline."
    )
    parser.add_argument(
        "--mode",
        choices=["check", "train"],
        default="check",
        help="'check' audits local TLVMC directory without training; 'train' executes full CV + transfer.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs" / "parkinsons_tlvmc_fog.yml",
        help="Versioned frozen protocol YAML file.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional local git-ignored TLVMC dataset directory override.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional local git-ignored output directory override.",
    )
    parser.add_argument(
        "--max-files-per-cohort",
        type=int,
        default=None,
        help="Optional cap on recordings per cohort for fast local smoke runs.",
    )
    return parser


def _print_download_instructions(target_dir: Path) -> None:
    print(
        "\n[TLVMC DATA NOT FOUND LOCALLY]\n"
        f"Expected directory: {target_dir.resolve()}\n\n"
        "How to acquire legitimately as an individual researcher:\n"
        "  1. Log into your Kaggle account and accept the rules at:\n"
        "     https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction/rules\n"
        "  2. Download via Kaggle CLI (after configuring ~/.kaggle/kaggle.json) or browser:\n"
        "     kaggle competitions download -c tlvmc-parkinsons-freezing-gait-prediction -p data/real_world/tlvmc_fog\n"
        "  3. Extract the zip inside data/real_world/tlvmc_fog/ so it contains:\n"
        "     - tdcsfog_metadata.csv  and  train/tdcsfog/*.csv\n"
        "     - defog_metadata.csv    and  train/defog/*.csv\n"
        "     - subjects.csv\n"
        "  4. Verify locally (no training):\n"
        "     python scripts/run_tlvmc_fog_study.py --mode check\n"
        "  5. Run full leakage-safe training:\n"
        "     python scripts/run_tlvmc_fog_study.py --mode train\n"
        "\nKeep raw competition data strictly inside git-ignored data/ and do not redistribute.\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = TLVMCProtocolConfig.from_yaml(args.config)
    updates = {}
    if args.data_dir is not None:
        updates["data_dir"] = str(args.data_dir)
    if args.output_dir is not None:
        updates["output_dir"] = str(args.output_dir)
    if args.max_files_per_cohort is not None:
        updates["max_files_per_cohort"] = int(args.max_files_per_cohort)
    if updates:
        config = config.model_copy(update=updates)

    try:
        refs, audit = discover_tlvmc_recordings(config.data_dir, config)
    except FileNotFoundError:
        _print_download_instructions(Path(config.data_dir))
        return 1

    if args.mode == "check":
        print(json.dumps(audit, indent=2))
        return 0

    logger.info(
        f"Running TLVMC FoG study across {audit['n_total_recordings']} recordings "
        f"({audit['n_total_unique_subjects']} unique subjects)..."
    )
    res = run_tlvmc_fog_study(config, refs=refs, inventory_audit=audit)
    summary = res["summary"]
    cs = summary["cohort_summary"]

    print("\n================================================================================")
    print("  KAGGLE TLVMC FREEZING OF GAIT — POOLED PARTICIPANT-GROUPED CV RESULTS         ")
    print("================================================================================")
    print(
        f"Subjects: {cs['n_unique_subjects']} | Recordings: {cs['n_recordings']} | "
        f"Windows: {cs['n_total_windows']} | Any-FoG prevalence: {cs['any_fog_prevalence']*100:.2f}%\n"
    )
    for m_name, m in summary["pooled_cv_models"].items():
        ap = m["any_fog_auprc_primary"]
        auc = m["any_fog_auroc"]
        br = m["any_fog_brier"]
        print(
            f"  {m_name:24s} | Any-FoG AUPRC: {ap['point']:.3f} [{ap['ci_low']:.3f}, {ap['ci_high']:.3f}] | "
            f"AUROC: {auc['point']:.3f} | Brier: {br['point']:.3f} | Subtype mAP: {m['subtype_mean_ap']:.3f}"
        )

    if summary["cross_domain_transfer"]:
        print("\n--- CROSS-DOMAIN TRANSFER (ZERO SHARED SUBJECTS) ---")
        for dir_key, d in summary["cross_domain_transfer"].items():
            print(
                f"  {dir_key} (train_subj={d['n_train_subjects']}, test_subj={d['n_test_subjects_disjoint']}, "
                f"excluded_shared={len(d['excluded_shared_subjects'])}, test_fog={d['test_freeze_prevalence']*100:.2f}%):"
            )
            for m_name, m in d["models"].items():
                ap = m["any_fog_auprc_primary"]
                auc = m["any_fog_auroc"]
                print(
                    f"    {m_name:24s} | AUPRC: {ap['point']:.3f} [{ap['ci_low']:.3f}, {ap['ci_high']:.3f}] | "
                    f"AUROC: {auc['point']:.3f} | Brier: {m['any_fog_brier']['point']:.3f}"
                )

    print(f"\nOutputs saved locally to: {Path(res['output_dir']).resolve()}")
    print("================================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
