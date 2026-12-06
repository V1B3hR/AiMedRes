"""
Parkinson's Disease Scientific Research Package.
Implements Phase 2.1 decoupled, typed, leakage-free reproducibility pipeline.
"""

from .config import ParkinsonsPipelineConfig
from .manifest import compute_file_sha256, generate_experiment_manifest
from .pipeline import ParkinsonsResearchPipeline
from .uci_daphnet import (
    DaphnetProtocolConfig,
    DaphnetRecording,
    extract_windows_for_recordings,
    load_daphnet_recordings,
    run_daphnet_stage_d,
    split_participants_before_windowing,
)
from .uci_diagnostic import (
    DiagnosticProtocolConfig,
    parse_diagnostic_subjects,
    run_diagnostic_stage_c,
)
from .uci_telemonitoring import (
    TelemonitoringProtocolConfig,
    audit_uci_datasets,
    build_participant_progression_table,
    participant_cluster_bootstrap_ci,
    run_telemonitoring_stage_b,
)

__all__ = [
    "DaphnetProtocolConfig",
    "DaphnetRecording",
    "DiagnosticProtocolConfig",
    "ParkinsonsPipelineConfig",
    "ParkinsonsResearchPipeline",
    "TelemonitoringProtocolConfig",
    "audit_uci_datasets",
    "build_participant_progression_table",
    "compute_file_sha256",
    "extract_windows_for_recordings",
    "generate_experiment_manifest",
    "load_daphnet_recordings",
    "parse_diagnostic_subjects",
    "participant_cluster_bootstrap_ci",
    "run_daphnet_stage_d",
    "run_diagnostic_stage_c",
    "run_telemonitoring_stage_b",
    "split_participants_before_windowing",
]
