# gpu_ext: Safe and Programmable OS-Level GPU Resource Management with eBPF

Extending Linux GPU drivers and GPU devices with eBPF for safe, dynamic, and full-stack memory management, scheduling, and observability.

For ASPLOS '27 camera-ready paper-to-evidence links, supplementary experiments, raw-data paths, and CPU-only reproduction commands, start with the [artifact guide](ARTIFACT.md).

## Overview

Modern GPU workloads (LLM inference, vector databases, GNN training, multi-tenant serving) exhibit diverse memory access patterns and scheduling requirements. Fixed, one-size-fits-all GPU driver policies cannot adapt across workloads and deployments.

**gpu_ext** provides a safe, dynamic, and full-stack OS interface for GPU resource management by decoupling policy triggers from asynchronous resource state transitions across the host driver and GPU device:

- **Memory Management**: Pluggable host/device eviction and prefetch policies through driver `struct_ops` hooks and validated state transitions
- **Scheduling**: Per-process timeslice, priority, preemption, and device-side thread-block scheduling policies
- **Observability**: Low-overhead warp-uniform device-side and cross-layer tracing tools for memory and scheduling events

Inspired by Linux kernel's `sched_ext`, `gpu_ext` brings eBPF extensibility to GPU drivers and devices.

Note: the device-side eBPF runtime and SIMT verifier path referenced by `gpu_ext` is based on [bpftime](https://github.com/eunomia-bpf/bpftime).

## Structure

```
├── extension/          # eBPF policies, userspace loaders, trace tools
├── kernel-module/      # Modified NVIDIA kernel modules with eBPF hooks
│   └── nvidia-module/  #   NVIDIA Open GPU Kernel Modules (pinned at c4fd5655, 610.43.02 transition-validator port)
├── workloads/          # Paper workloads (llama.cpp, vLLM, PyTorch, FAISS, 7 prior-policy ports, LMCache)
├── libbpf/             # libbpf submodule
├── bpftool/            # bpftool submodule
├── vmlinux/            # vmlinux BTF headers
├── microbench/         # Microbenchmarks (compute/memory/device)
├── scripts/            # Shared utilities and CPU-only artifact reanalysis/figure scripts
├── tools/              # Helper tools
└── docs/               # Documentation, safety design guide, and ASPLOS '27 paper submodule (docs/paper/)
```

**Policies in `extension/`**:

| Category | Policies |
|----------|----------|
| Eviction | FIFO, LFU, MRU, PID-quota, freq-decay, FIFO-chance |
| Prefetch | none, always-max, adaptive-sequential, adaptive-tree-iter, stride, PID-tree, PID-eviction |
| Scheduling | timeslice control, preemption control |
| Tracing | chunk_trace, prefetch_trace, gpu_sched_trace |

## Prerequisites

```bash
# Ubuntu 22.04+
sudo apt-get install -y --no-install-recommends \
    build-essential gcc g++ make \
    clang llvm \
    libelf1 libelf-dev zlib1g-dev \
    pkg-config

# Or use the Makefile shortcut:
make install
```

Additional requirements:
- **Kernel module build**: Linux kernel headers (`linux-headers-$(uname -r)`), CUDA 12.8+ (most revision measurements used Linux 6.15.11 and CUDA 12.9)
- **Workloads**: Python 3.12+ with [`uv`](https://docs.astral.sh/uv/) package manager
- **Nix users**: `nix develop` provides a ready-to-use shell environment

## Build

### 1. Build eBPF Policies

```bash
make build    # Compiles all BPF policies + userspace loaders
```

This builds libbpf and bpftool from submodules, then compiles each `.bpf.c` policy into BPF bytecode (`.bpf.o`) and a userspace loader binary. BPF objects and skeleton headers go to `extension/.output/`; loader binaries are placed directly in `extension/`.

Some optional extension binaries require extra host dependencies:
- `sched_gpu_*` needs `SCX_INCLUDE_DIR=/path/to/linux/tools/sched_ext/include`
- `prefetch_adaptive_*` needs CUDA/NVML headers and stubs
- `test_preempt_demo` / `test_preempt_multi` need CUDA driver headers and stubs

### 2. Build Kernel Module

The modified NVIDIA kernel module submodule (`kernel-module/nvidia-module`, [`eunomia-bpf/gpu_ext-kernel-modules`](https://github.com/eunomia-bpf/gpu_ext-kernel-modules)) adds BPF `struct_ops` hook points to `nvidia-uvm` for memory management and to `nvidia` for GPU scheduling.

- The pinned submodule commit (`c4fd5655`, branch `port/nvidia-610.43.02`, built in CI on Linux 6.15.11) carries the validated transition checks described in Appendix A and [docs/revision-safety-design.md](docs/revision-safety-design.md).
- Most ASPLOS '27 revision GPU measurements ran on Linux 6.15.11 / CUDA 12.9 with the NVIDIA `575.57.08` branches (`test-sched`, `revision/gpu-storage-decision-575`) of `gpu_ext-kernel-modules`; see [ARTIFACT.md](ARTIFACT.md) for the exact revision recorded for each campaign.

```bash
cd kernel-module/nvidia-module
make modules -j$(nproc)
```

This runs two stages automatically: first builds OS-agnostic driver objects (`src/nvidia/`, `src/nvidia-modeset/`), then builds kernel modules via Kbuild.

Output:
```
kernel-open/nvidia.ko
kernel-open/nvidia-modeset.ko
kernel-open/nvidia-drm.ko
kernel-open/nvidia-uvm.ko      # Contains eBPF hooks
```

### 3. Load Custom Kernel Module (insmod only)

> **IMPORTANT**: Only use `insmod` for temporary loading. **NEVER run `make modules_install`** or copy `.ko` files to `/lib/modules/`. The custom modules are loaded into the running kernel only and automatically revert to the system NVIDIA driver on reboot. This ensures system stability — if anything goes wrong, a simple reboot restores the original driver.

```bash
# Unload system modules
sudo systemctl stop nvidia-persistenced 2>/dev/null || true
sudo systemctl stop gdm3 2>/dev/null || true
sleep 2
sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia 2>/dev/null || true

# Load custom modules via insmod (in dependency order)
sudo insmod kernel-module/nvidia-module/kernel-open/nvidia.ko
sudo insmod kernel-module/nvidia-module/kernel-open/nvidia-modeset.ko
sudo insmod kernel-module/nvidia-module/kernel-open/nvidia-drm.ko
sudo insmod kernel-module/nvidia-module/kernel-open/nvidia-uvm.ko

# Restart display manager
sudo systemctl start gdm3 2>/dev/null || true

# Verify
lsmod | grep nvidia
```

To revert to system modules at any time (without reboot):
```bash
sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia
sudo modprobe nvidia && sudo modprobe nvidia_uvm
```

For detailed troubleshooting, see [docs/driver_docs/MODULE_LOAD_UNLOAD_GUIDE.md](docs/driver_docs/MODULE_LOAD_UNLOAD_GUIDE.md).

### 4. Load an eBPF Policy

With the custom kernel module loaded, attach a policy:

```bash
# Run a policy loader (stays in foreground, Ctrl-C to detach)
sudo ./extension/prefetch_adaptive_sequential

# Or run in background
sudo ./extension/eviction_lfu &

# Verify eBPF programs are attached
sudo bpftool prog list | grep struct_ops
```

## Workloads and Paper Alignment (ASPLOS '27)

All ASPLOS '27 camera-ready figures, tables, raw-data paths, and CPU-only reanalysis scripts are indexed in [`ARTIFACT.md`](ARTIFACT.md). Workload build/run guides live in [`workloads/README.md`](workloads/README.md).

| Workload / Evaluation | Paper (ASPLOS '27) | Description & Headline Result |
|-----------------------|--------------------|-------------------------------|
| Single-tenant microbenchmarks | RQ1, Fig. 6 (`fig:clc-policies`) | Strided vector-add prefetch (1.77× host-device) and GEMM block scheduling (−11% under moderate imbalance) |
| `llama.cpp` | RQ1, Fig. 7 (`fig:llama-expert-offload`) | MoE expert offloading (GPT-OSS-120B, 59 GiB): 1.76× decode over `cudaMemAdvise`, 4.8× over `ncmoe=64` |
| `vLLM` + LMCache disk | RQ1, Fig. 8 (`fig:vllm-kv-offload`), §6.2 | KV-cache offloading (Qwen3-30B-A3B-FP8): 1.7–2× TTFT improvement and 27.3% mean TPOT reduction vs. vLLM CPU offload; LMCache disk write-budget scheduling cuts read p99 by 61.9% vs. FIFO |
| `PyTorch` GNN | RQ1, Fig. 9 (`fig:gnn-epoch`) | GCN training with UVM oversubscription (1M–15M nodes): 2.65× transparent speedup, 1.44× additional with user prefetch |
| `FAISS` | RQ1, Fig. 10 (`fig:faiss-perf`) | Vector search on SIFT 20M/50M/100M: 21–40% build reduction, 10–16% search latency reduction |
| Multi-tenant scheduling & memory | RQ1, Fig. 11–12 (`fig:all-kernels-priority`, `fig:two-tenant`) | Compute LC p99 −96%; memory+sched −1.2% to −12.0% over sched alone; two-tenant co-location LC TPOT −40–45%, TTFT −14–20%, BE GNN +28% |
| Seven prior-system policy ports | RQ1, Table 2, Fig. 14 (`fig:matched-ports`) | Matched-policy ports of MoE-Infinity, Expert Buffering, FineMoE, Hummingbird, POD-Attention, XSched, and GPREEMPT (main metrics within <2% of native) |
| Mechanism & observability cost | RQ2, Fig. 13 & Fig. 15 (`fig:microbench`, `fig:obs-overhead`) | <0.2% empty-hook host overhead; 3–14% (P40) and 0.22–5.57% (RTX 5090) device observability overhead vs. NVBit; 60–80% device overhead reduction vs. eGPU |
| Safety & transition validation | Table 1 (`tab:safety-rules`), Appendix A Table 3 (`tab:appendix-simt-pairs`) | Transition validation and PREVAIL + SIMT verifier details ([docs/revision-safety-design.md](docs/revision-safety-design.md)) |

CPU-only verification (no GPU required):
```bash
python3 -B scripts/artifact/reanalyze.py --campaign all
python3 -B scripts/artifact/reanalyze_adaptive.py
```

Quick start for a GPU workload:
```bash
cd workloads/llama.cpp
uv sync
uv run python configs/bench.py --uvm -o results/uvm_baseline.json
```

## Paper

> **Safe and Programmable OS-Level GPU Resource Management with eBPF**
> Yusheng Zheng\*, Tong Yu\* (\*equal contribution), Yiwei Yang, Minghui Jiang, Xiangyu Gao, Jianchang Su, Wenan Mao, Wei Zhang, Dan Williams, and Andi Quinn
> *Proceedings of the 32nd ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS '27)*, April 11–15, 2027, Heraklion, Greece
> DOI: [10.1145/3845814.3850045](https://doi.org/10.1145/3845814.3850045) · Preprint: [arXiv:2512.12615](https://arxiv.org/abs/2512.12615) · Camera-ready source: `docs/paper/` ([`yunwei37/gpu-ext-paper`](https://github.com/yunwei37/gpu-ext-paper))

```bibtex
@inproceedings{zheng2027gpuext,
  title     = {Safe and Programmable OS-Level GPU Resource Management with eBPF},
  author    = {Zheng, Yusheng and Yu, Tong and Yang, Yiwei and Jiang, Minghui and Gao, Xiangyu and Su, Jianchang and Mao, Wenan and Zhang, Wei and Williams, Dan and Quinn, Andi},
  booktitle = {Proceedings of the 32nd ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS '27)},
  year      = {2027},
  month     = apr,
  location  = {Heraklion, Greece},
  publisher = {Association for Computing Machinery},
  isbn      = {979-8-4007-3012-2/2027/04},
  doi       = {10.1145/3845814.3850045}
}
```

Documentation sync note: when paper-facing claims, policies, or benchmark configurations change, update this file, [ARTIFACT.md](ARTIFACT.md), [docs/README.md](docs/README.md), and [workloads/README.md](workloads/README.md) together.

## Status & Roadmap

### Completed (ASPLOS '27)

- [x] **Cross-VA-block proactive prefetch & eviction**: eBPF `struct_ops` and workqueue-based asynchronous prefetch/eviction evaluated end-to-end across llama.cpp, vLLM, PyTorch GNN, FAISS, and MoE/KV-cache ports.
- [x] **GPU kernel submission-level scheduling**: `bpf_nv_gpu_preempt_tsg` kfunc and TSG timeslice/priority control (`gpreempt`, `xsched`, multi-tenant LC+BE).
- [x] **Transition validation & SIMT verification**: Resource-specific transition validators in `kernel-module/nvidia-module` (`c4fd5655`) and PREVAIL + uniformity SIMT checks ([docs/revision-safety-design.md](docs/revision-safety-design.md)).
- [x] **Matched-policy reimplementations of seven prior systems**: MoE-Infinity, Expert Buffering, FineMoE, Hummingbird, POD-Attention, XSched, and GPREEMPT, plus LMCache local-disk scheduling.
- [x] **CPU-GPU coordinated scheduling prototype**: Combined `sched_ext` + GPU memory/scheduling policies (FPRS / xCoord, see `docs/experiment/plans/xcoord.md`).

### Ongoing & Future Work

- [ ] **Broader portable CPU reanalysis**: Expand `scripts/artifact/` beyond the currently automated campaigns and figures (see [ARTIFACT.md#open-items](ARTIFACT.md#open-items)).
- [ ] **Strict verifier-enabled device-policy runtime**: Complete end-to-end strict-mode SIMT enforcement on the deployed device performance build.
- [ ] **Multi-vendor portability**: Adapt host hooks toward Linux HMM/DRM scheduling and vendor-neutral GPU IRs.

## Related

- [bpftime](https://github.com/eunomia-bpf/bpftime) - GPU device-side eBPF runtime and SIMT verifier

## License

MIT
