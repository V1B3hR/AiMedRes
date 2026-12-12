#!/usr/bin/env python3
"""
GPU-Accelerated PyTorch 1D-ResNet Runner for Kaggle TLVMC Freezing of Gait.

Executes raw-signal 4-channel (AccV, AccML, AccAP, AccMag @ 100 Hz) multi-task
training on CUDA (e.g., NVIDIA GeForce RTX 4070) using the exact same whole-Subject
splits and anti-leakage controls as `scripts/run_tlvmc_fog_study.py`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from aimedres.research.parkinsons.tlvmc_fog_dl import (
    TLVMCDLConfig,
    run_tlvmc_fog_dl_study,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train GPU-accelerated Hybrid 1D-ResNet on Kaggle TLVMC Freezing of Gait."
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    updates = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "n_folds": args.n_folds,
    }
    if args.data_dir is not None:
        updates["data_dir"] = str(args.data_dir)
    if args.output_dir is not None:
        updates["output_dir"] = str(args.output_dir)
    config = TLVMCDLConfig(**updates)

    res = run_tlvmc_fog_dl_study(config)
    s = res["summary"]
    m = s["pooled_cv_resnet1d"]
    cs = s["cohort_summary"]
    dev = s["compute_device"]

    print("\n================================================================================")
    print(f"  TLVMC 1D-RESNET ({dev['name']}) — POOLED PARTICIPANT-GROUPED CV RESULTS")
    print("================================================================================")
    print(
        f"Subjects: {cs['n_unique_subjects']} | Recordings: {cs['n_recordings']} | "
        f"Windows: {cs['n_total_windows']} (shape={cs['window_shape']})\n"
    )
    ap = m["any_fog_auprc_primary"]
    auc = m["any_fog_auroc"]
    br = m["any_fog_brier"]
    f1 = m["any_fog_f1_at_0_5"]
    print(
        f"  resnet1d_multitask | Any-FoG AUPRC: {ap['point']:.3f} [{ap['ci_low']:.3f}, {ap['ci_high']:.3f}] | "
        f"AUROC: {auc['point']:.3f} | Brier: {br['point']:.3f} | F1@0.5: {f1['point']:.3f} | "
        f"Subtype mAP: {m['subtype_mean_ap']:.3f}"
    )
    print(f"  Subtypes AUPRC: {m['subtype_auprc']}")

    if s["cross_domain_transfer"]:
        print("\n--- CROSS-DOMAIN TRANSFER (ZERO SHARED SUBJECTS) ---")
        for dir_key, d in s["cross_domain_transfer"].items():
            dm = d["metrics"]
            dap = dm["any_fog_auprc_primary"]
            dauc = dm["any_fog_auroc"]
            print(
                f"  {dir_key:18s} | AUPRC: {dap['point']:.3f} [{dap['ci_low']:.3f}, {dap['ci_high']:.3f}] | "
                f"AUROC: {dauc['point']:.3f} | Brier: {dm['any_fog_brier']['point']:.3f} | "
                f"Subtype mAP: {dm['subtype_mean_ap']:.3f}"
            )
    print(f"\nOutputs saved locally to: {Path(res['output_dir']).resolve()}")
    print("================================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
