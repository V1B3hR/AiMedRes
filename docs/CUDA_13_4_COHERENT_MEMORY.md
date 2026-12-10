# CUDA 13.4 coherent-memory compatibility

## Scope

CUDA 13.4 / NVIDIA driver r615 changes the default coherent-GPU memory mode
from NUMA to Coherent Driver-based Managed Memory (CDMM) on Linux systems with
GH200, GB200, GB300, or Vera Rubin GPUs. This is a node-wide driver setting;
it is not an AiMedRes application setting.

This change does **not** apply merely because a host has an NVIDIA GPU. In
particular, a non-coherent GPU or a non-Linux host should not be configured
from this document. Confirm the GPU model, operating system, and installed
driver on the target node first.

## AiMedRes assessment

The maintained GPU paths use normal framework device memory and explicit data
movement:

- PyTorch training chooses a CUDA device and moves tensors/models with `.to()`.
- Mixed precision uses PyTorch AMP.
- Experimental imaging preprocessing uses `cupy.asarray()` to copy an array
  to the GPU.

Repository searches found no direct `cudaMallocManaged`, CUDA Unified Memory,
NVHPC, OpenACC, or OpenMP-offload use. Therefore, no source change is required
for the maintained paths solely because of this default change. This is a
static code assessment, not a validation on a coherent-GPU node.

## Target-node pre-upgrade check

Run these commands on each affected Linux node and retain the output with the
workload run record:

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
grep Coherent /proc/driver/nvidia/params
```

Interpret the driver parameter as follows:

- `CoherentGPUMemoryMode: "driver"` means CDMM mode.
- `CoherentGPUMemoryMode: "numa"` means NUMA mode.
- A missing parameter is not proof that the node is unaffected; establish the
  hardware/driver support status with the node administrator or NVIDIA's
  release documentation.

The training orchestrator records detected NVIDIA driver version(s) and, when
the Linux parameter is readable, `coherent_gpu_memory_mode` in its JSON
summary. It records an observation only; it does not change a node setting.

## If a workload depends on automatic migration

AiMedRes does not currently contain such a workload. If a locally added
component uses Unified/managed memory or automatic page migration, keep the
node in NUMA mode until it has been tested in CDMM mode. An administrator can
set NUMA mode persistently and reboot (or reload the driver) with:

```bash
echo 'options nvidia NVreg_CoherentGPUMemoryMode=numa' \
  | sudo tee /etc/modprobe.d/nvidia-openrm.conf
echo 'options nvidia-uvm uvm_disable_sam_migration=false' \
  | sudo tee -a /etc/modprobe.d/nvidia-openrm.conf
```

Do not apply these settings to an unconfirmed platform. They affect every
workload on the node. Before upgrading production research infrastructure,
run representative training and imaging workloads in staging, compare outputs
and performance with the prior driver, and preserve the run summaries.
