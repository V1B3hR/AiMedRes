"""Unit tests for CUDA environment metadata recorded by the training CLI."""

from aimedres.cli.train import (
    _parse_coherent_gpu_memory_mode,
    _parse_nvidia_smi_gpu_rows,
)


def test_parse_coherent_gpu_memory_mode_accepts_quoted_and_unquoted_values():
    assert _parse_coherent_gpu_memory_mode('CoherentGPUMemoryMode: "driver"') == "driver"
    assert _parse_coherent_gpu_memory_mode("CoherentGPUMemoryMode: numa") == "numa"


def test_parse_coherent_gpu_memory_mode_ignores_other_parameters():
    assert _parse_coherent_gpu_memory_mode("SomeOtherParameter: driver") is None


def test_parse_nvidia_smi_gpu_rows_keeps_name_and_driver_version():
    output = "NVIDIA GH200, 615.42.01\nNVIDIA GB200, 615.42.01\n"

    assert _parse_nvidia_smi_gpu_rows(output) == [
        ("NVIDIA GH200", "615.42.01"),
        ("NVIDIA GB200", "615.42.01"),
    ]
