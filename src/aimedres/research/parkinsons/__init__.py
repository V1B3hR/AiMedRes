"""
Parkinson's Disease Scientific Research Package.
Implements Phase 2.1 decoupled, typed, leakage-free reproducibility pipeline.
"""

from .config import ParkinsonsPipelineConfig
from .manifest import compute_file_sha256, generate_experiment_manifest
from .physionet_gaitpdb import (
    GaitPDBProtocolConfig,
    GaitPDBWalkRef,
    discover_gaitpdb_recordings,
    extract_gaitpdb_windows_for_walk,
    run_gaitpdb_study,
)
from .pipeline import ParkinsonsResearchPipeline
from .tlvmc_fog import (
    TLVMCProtocolConfig,
    TLVMCRecordingRef,
    discover_tlvmc_recordings,
    extract_tlvmc_windows_for_recording,
    run_tlvmc_fog_study,
    split_tlvmc_subjects_before_windowing,
)
from .tlvmc_fog_dl import (
    FoGResNet1D,
    TLVMCDLConfig,
    extract_tlvmc_raw_windows_for_recording,
    run_tlvmc_fog_dl_study,
)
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
    "FoGResNet1D",
    "GaitPDBProtocolConfig",
    "GaitPDBWalkRef",
    "ParkinsonsPipelineConfig",
    "ParkinsonsResearchPipeline",
    "TLVMCDLConfig",
    "TLVMCProtocolConfig",
    "TLVMCRecordingRef",
    "TelemonitoringProtocolConfig",
    "audit_uci_datasets",
    "build_participant_progression_table",
    "compute_file_sha256",
    "discover_tlvmc_recordings",
    "extract_tlvmc_raw_windows_for_recording",
    "extract_tlvmc_windows_for_recording",
    "extract_windows_for_recordings",
    "generate_experiment_manifest",
    "load_daphnet_recordings",
    "parse_diagnostic_subjects",
    "participant_cluster_bootstrap_ci",
    "run_daphnet_stage_d",
    "run_diagnostic_stage_c",
    "run_telemonitoring_stage_b",
    "run_tlvmc_fog_dl_study",
    "run_tlvmc_fog_study",
    "split_participants_before_windowing",
    "split_tlvmc_subjects_before_windowing",
]
