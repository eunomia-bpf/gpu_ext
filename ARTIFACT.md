# Artifact: results, sources, and reproduction

This is the repository entry point, not a manuscript edit. Updated 2026-12-31 (aligned to ASPLOS '27 camera-ready `docs/paper` @ `5df29694`, DOI `10.1145/3845814.3850045`; dated 2026-09-09/10 records preserved verbatim below).
The artifact is intentionally more detailed than the paper: it retains all
historical results, supplementary measurements, failed attempts and limitations.
Newer measurements do not silently replace the paper's selected cohort.

## Start here

| Goal | Entry |
| --- | --- |
| Find the measurements used by the current paper | [Paper-to-evidence map](#paper-to-evidence-map) |
| Recalculate or render published measurements without a GPU | [CPU-only reproduction](#cpu-only-reproduction) |
| Find additional experiments and negative results | [Supplementary and historical results](#supplementary-and-historical-results) |
| Build and run a workload again | [Runtime reproduction](#runtime-reproduction) |
| Understand remaining release gaps | [Open items](#open-items) |
| Navigate implementation, commands and records by role | [Artifact documentation index](docs/artifact/README.md) |

The organization is logical; existing source and raw-data paths stay in place
so old reports and commands retain their meaning:

```text
ARTIFACT.md                 current navigation and scope
scripts/artifact/           CPU reanalysis and figure-reproduction commands
docs/artifact/              command reference and runtime dependency maps
workloads/<system>/         source, workload instructions, dated reports
  raw/ or results*/        immutable run records and derived summaries
microbench/                mechanism and device microbenchmarks
docs/experiment/            design notes, safety evidence, deployment records
docs/eval/agent/            agent-study reports and current prompt templates
docs/paper/                manuscript and its selected plot inputs (read-only here)
```

Read the dated report before using a raw directory. A historical `run.sh` is
an execution record, not necessarily a portable launcher: it may contain the
original machine's build paths, module locations or process IDs. Failed runs
are retained as failures, not counted as successful performance measurements.

## Reading status and adding results

Keep these completion claims separate:

| Status | What it establishes | What it does not establish |
| --- | --- | --- |
| Measured | The linked campaign completed its stated cells and produced the reported metric. | A full original-system reproduction, or a win over every control. |
| Built | The stated source and configuration compiled. | A newly measured performance result. |
| Reanalyzed / rendered | Published summaries or plot inputs reproduce the stated statistics or figure. | A fresh GPU run or reconstruction from every request log. |
| Runtime-reproduced | The documented workload was built and run in the stated environment. | Portability to an untested machine or driver. |
| Open / historical | Work remains, or the record describes an earlier state. | Current completion. |

For each completed step, keep the dated report beside its workload, link the
source/build/run entrypoints and raw cohort there, and add its navigation link
here. Record baseline, native-policy and BPF arms by their actual meaning;
include units, timing boundaries, estimator, sample count and limitations.
Keep new optimizations and extra blocks separate from the paper-selected
cohort. Do not replace old numbers, failed attempts or adverse comparisons.
Publish source, small records and reports; keep regenerable builds, models
and cache payloads outside Git. No directory move or data deletion is needed
to follow this organization.

The [documentation index](docs/README.md) and
[workload index](workloads/README.md) route readers here. Earlier plans remain
historical context; the dated evidence and open items below distinguish what
has actually been completed. Paper integration is separate and this session
does not edit the manuscript.

## Paper-to-evidence map

The current manuscript entry is [main.tex](docs/paper/main.tex) (pinned at ASPLOS '27
camera-ready `5df29694`, *Safe and Programmable OS-Level GPU Resource Management with eBPF*),
which includes `tex-revision/`; the older `tex/` tree is historical. Each row lists both
the final ASPLOS '27 camera-ready Figure/Table number and its stable LaTeX label.
These links locate evidence; they do not imply every GPU experiment has been
rerun from a fresh checkout.

| Paper item (ASPLOS '27) | Selected source / report | Important scope |
| --- | --- | --- |
| Fig. 14 / Table 2 (`fig:matched-ports`, `tab:published-policies`) | [Seven-panel data](docs/paper/tex-revision/img/results-raw/revision/matched-policy-panels.json), [plot source](docs/paper/tex-revision/img/results-raw/revision/plot_port_panels.py) | The older [five-panel data](workloads/matched-ports/port-panels.json) is not the current figure. |
| MoE-Infinity | [Protected five-pair report](workloads/moe-infinity/results-paper-v3-protected-575.md), [workload](workloads/moe-infinity/README.md) | Figure uses mode medians; prose reductions use geometric means of within-pair TTFT ratios. |
| Expert Buffering | [Section-VI comparison](workloads/expert-buffering-policy/section-vi/results-performance-575-20260903.md) | Current panel uses whole-expert demand loads; throughput is a different retained metric. |
| FineMoE | [Performance report](workloads/finemoe/results-performance.md) | Figure baseline is all-positive speculative prefetch. Demand-only is also measured and must not be omitted when discussing all controls. |
| Hummingbird | [Host-policy comparison](workloads/hummingbird/results-575-20260903.md) | Periodic and BurstGPT arrivals; supplementary host/device experiment is separate. |
| POD-Attention | [Operator report](workloads/pod-attention/results-575-20260903.md) | Llama decode batch 128, two-stream FlashAttention baseline; operator averages are not five-run medians. |
| XSched | [Scheduling point data](workloads/gpreempt/figures/scheduling-comparison-2x2.points.json), [workload](workloads/xsched/README.md) | Paper's Level-1 metric is submission-to-first-block latency, not the supplemental Level-2 service p99. |
| GPREEMPT | [Load study](workloads/gpreempt/results-load-study-575-20260903.md), [LC-knee study](workloads/gpreempt/results-lc-knee-575-20260903.md) | Identify arrival rates and continuous-load groups before comparing numbers. |
| LMCache local-disk paragraph | [Write-budget report](workloads/lmcache-disk/results-575-gds-write-budget-20260907.md), [25 raw cells and paired analysis](workloads/lmcache-disk/raw/gds-write-budget-575-20260907-five-block-02/) | FIFO / native200 / bpf200 read p99: 323.707 / 123.141 / 118.097 ms. Scheduled-arrival storage latency, not vLLM TTFT. |
| Fig. 15 (`fig:obs-overhead`, originally Table 1) | [Selected plot data](docs/paper/tex-revision/img/results-raw/revision/obs-with-array-data.json), [original 5090 campaign](workloads/llama.cpp/observability_overhead/revision-rq4/results-table1-warp-plt-575-06/README.md), [GPU-array extension](workloads/llama.cpp/observability_overhead/revision-rq4/results-onevalue-array-bootstrap-575-20260907/README.md) | Prefill token/s loss. Current 5.57% bar is the first five GPU-array pairs; the ten-pair extension is 5.40%. Both remain. |
| Fig. 11 (`fig:all-kernels-priority`) | [Current memory/scheduling observation CSV](docs/paper/tex-revision/img/results-raw/revision/memory-oversubscription-cells.csv), [notes](docs/paper/tex-revision/img/results-raw/revision/memory-composition-notes.md) | Do not substitute the earlier single-workload `fig13-fast` campaign for the current multi-kernel figure. |
| Fig. 6 (`fig:clc-policies`) | [CLC data and plots](docs/paper/img/results-raw/clc/) | Historical cluster-launch-control experiment. |
| Fig. 7 (`fig:llama-expert-offload`), Fig. 8 (`fig:vllm-kv-offload`) | [llama.cpp figure sources](docs/paper/img/results-raw/llama.cpp/), [vLLM figure sources](docs/paper/img/results-raw/vllm/) | Original case studies, not the new matched-policy ports. |
| Fig. 9 (`fig:gnn-epoch`), Fig. 10 (`fig:faiss-perf`) | [GNN source](workloads/pytorch/benchmark_gnn_uvm.py), [GNN selected plot](docs/paper/tex-revision/img/results-raw/revision/plot_gnn_compact.py), [FAISS workload](workloads/faiss/README.md) | Retain application-prefetch and allocation controls. |
| Fig. 12 (`fig:two-tenant`), Fig. 13 (`fig:microbench`) | [Co-location sources](docs/paper/img/results-raw/multi-tenant/), [runtime microbench sources](docs/paper/img/results-raw/runtime/) | Different workloads and denominators from policy-port figures. |
| Table 1, Appendix A / Table 3 (`tab:safety-rules`, `tab:appendix-simt-pairs`), safety & agent workflow | [Implementation & safety guide](docs/revision-safety-design.md), [safety evidence](docs/experiment/revision-safety/), [agent materials](docs/eval/agent/README.md), [original transcript inventory](docs/experiment/revision-artifact-inventory.md) | Appendix A links directly to `docs/revision-safety-design.md`. Current prompt templates are not the missing original study transcripts. |

## CPU-only reproduction

For the paper-selected MoE and LMCache write-budget campaigns and the
supplemental physical-reclaim and XSched Level-2 campaigns, the following
standard-library-only command checks the five configured campaigns (90 planned
cells: 15 + 25 + 15 + 15 + 20) and recomputes per-arm medians and within-block
statistics from all 70 committed cell summaries (the four committed campaigns
`lm`, `xsched`, `storage`, `moe`; the supplemental 20-cell `xsched-route` raw
`result.json` files were not committed to Git and are summarized in
`workloads/xsched/raw/level2-native-route-20260910-082400/README.md`). Additionally,
`python3 -B scripts/artifact/reanalyze_adaptive.py` audits all 25 committed cells
(150 requests) of the supplemental MoE adaptive byte-governor campaign:
comparisons:

```sh
python3 -B scripts/artifact/reanalyze.py --campaign all
```

It also works from another working directory when called by its absolute
script path. This was executed successfully on 2026-09-09; the numbers match
`--campaign moe`, `--campaign storage`, `--campaign lm`, `--campaign xsched`
or `--campaign xsched-route` selects one,
and `--output NEW_FILE` saves the report without overwriting an existing file.
This recomputes statistics from cell summaries, not GPU measurements or every
per-request timestamp. Missing records are reported explicitly.
See the [entrypoint reference](docs/artifact/reanalysis.md) for source maps,
output files and the exact statistic definitions.

MoE throughput medians remain 11.896381 / 11.223299 / 11.190012 token/s
for baseline/native/BPF; first-visible-text TTFT medians remain
1975.941635 / 1513.444654 / 1535.957289 ms. Its paired statistic is the
geometric mean of per-block ratios: BPF/native is 0.996540 for throughput
and 0.995129 for TTFT. All five pairs and adverse results remain visible.
The baseline is the dispatcher's count-cache eviction path; the BPF arm
uses userspace bpftime JIT selectors. This is the same-frontend policy
comparison, not a new GPU run or full original-system reproduction.

The storage mode retains all five arms (FIFO, native/BPF with 10 ms and
200 ms write-delay budgets), including per-block read-p99 and write-throughput
comparisons. It reproduces 323.706609 / 123.141164 / 118.096937 ms for
FIFO/native200/BPF200 and the BPF200/FIFO paired median change of -61.904198%.
The BPF200/native200 comparison includes two adverse pairs. These are
scheduled-arrival storage latencies, not vLLM TTFT or evidence of GPU-direct
P2P. The command does not recompute percentiles from individual requests.

To regenerate the paper-selected observability and seven-policy figures,
run from the repository root with Python 3 and Matplotlib available. Outputs
go only to a newly allocated directory, never the paper:

```sh
# On a new clone: fetch the pinned plot-source submodule (no paper build).
git submodule update --init --depth 1 -- docs/paper
artifact_out=$(mktemp -d /tmp/gpubpf-artifact.XXXXXX)
python3 -B scripts/artifact/reproduce_figures.py --out-dir "$artifact_out"
```

`docs/paper` is a separate Git repository, not an ordinary directory supplied
by cloning the parent repository. Initializing this one submodule is enough
for these two figures; the GPU/driver/model submodules are not needed.
The tested Python environment is Python 3.12.3, Matplotlib 3.6.3 and NumPy
1.26.4. The statistics-only `reanalyze.py` does not need Matplotlib or NumPy.

This command was executed successfully on 2026-09-09, also from another
working directory using the absolute script path. It produces both PDFs and
PNGs, the derived observability data, selected cells and a subset note. The
seven-panel figure renders published panel inputs, not every worker log.
Neither operation launches a GPU workload.

The unchanged observability plot's direct default invocation expects five
GPU-array pairs but its input was extended to ten. The wrapper explicitly
selects the paper's blocks 1--5 and derives their summary: 5.572554% mean
paired overhead. It also records the retained ten-block 5.400619% result.
The first five pairs are a subset, not an independent second experiment.
The wrapper fixes reproduction without modifying the paper, input records
or original plot source. It does not require historical Git objects, model
caches or GPU software. Choose a new output path for another invocation;
existing outputs are never overwritten.

Fresh-checkout observation, 2026-09-09: a depth-one, blob-filtered GitHub clone
at `d8f78200` successfully recalculated both 15-cell campaigns using only
the selected published JSON files. Figure generation initially reported the
uninitialized plot submodule; after initializing its pinned `62f5ed1` revision
with the command above, both figures generated with exit zero, including the
5.572554% selected and 5.400619% extended GPU-array results. The parent checkout
and paper submodule stayed clean. This used the Python packages already
installed on the host, but none of its original workload builds, model caches
or driver modules. It validates this CPU path, not a fresh OS installation or
all live GPU experiments.

Storage extension, 2026-09-09: the same independent GitHub clone was
fast-forwarded to `49f0f92c` and populated with the 25 published storage cell
records and their paired summary. Running its own
`python3 -B scripts/artifact/reanalyze.py --campaign all --output NEW_FILE`
completed all 55 cells with matching recorded summary statistics. The
output was written outside the clone; both the parent and manuscript
submodule stayed clean. This confirms the published CPU reanalysis path,
without the original workload builds, model cache or a GPU run.

MoE extension, 2026-09-09: the independent GitHub clone was fast-forwarded
to `578b9ed5`. Its own `reanalyze.py --campaign all` completed all 70 cells
using the published MoE block records alongside the existing campaigns;
the reported medians and paired statistics match the retained summaries.
The output stayed outside the clone, and both the parent and manuscript
submodule remained clean. No original runtime, model cache or GPU was used.

Camera-ready alignment verification, 2026-12-31: updated `docs/paper` from
`8cf95bd8` to the final ASPLOS '27 camera-ready commit `5df29694` (canonical URL
`https://github.com/yunwei37/gpu-ext-paper`; none of the plot scripts or JSON
inputs under `docs/paper/tex-revision/img/results-raw/revision/` changed between
`8cf95bd8` and `5df29694`). Re-ran `python3 -B scripts/artifact/reanalyze.py --campaign all`
(all 70 committed cells across `lm`, `xsched`, `storage`, `moe` match recorded
medians; supplemental `xsched-route` reports 0/20 committed JSON cells as noted
above) and `python3 -B scripts/artifact/reanalyze_adaptive.py` (`AUDIT PASSED`,
25/25 cells, 150/150 requests).

Use the estimator named in each report. A ratio of medians, median of paired
ratios, geometric mean of paired ratios, and mean per-pair overhead are
different quantities. Retain units, timing boundaries, cohort sizes and all
arms; lower latency and higher throughput have opposite improvement signs.

## Supplementary and historical results

These are additional evidence, not automatic replacements for the selected
paper cohort. Each linked report includes source/raw references and limits.

| Experiment | Evidence | Relationship to paper |
| --- | --- | --- |
| LMCache five-arm serving | [Report](workloads/lmcache-disk/results-575-lmcache-gds-five-arm-20260906.md) | Recompute, CPU, disk FIFO, native and BPF controls. |
| MoE adaptive byte-admission governor | [Results report](workloads/moe-infinity/results-adaptive-prefetch-575-20260910.md), [CPU audit](scripts/artifact/reanalyze_adaptive.py), [raw records](workloads/moe-infinity/raw/adaptive-prefetch-575/full-20260910-s/) | Five-arm A→B→A campaign: adaptive-native +1.06% vs unbounded ([1.002, 1.020]), 11.4× less logical prefetch traffic, 9.2× less unused-resident bytes; BPF port −1.5% vs native. Throughput and waste reported separately; reduced bytes alone are not claimed as a win. |
| Disk/UVM physical reclaim | [15-cell results](workloads/lmcache-disk/raw/diskuvm-physical-reclaim-20260909.pXYN4F/RESULTS.md), [interpretation and limits](workloads/lmcache-disk/gds-control/physical-reclaim-performance-analysis-20260909.md) | Warm generation throughput: stock/native/BPF 73.575/68.608/65.423 token/s. Negative policy result; CPU-staged disk restore, not demonstrated GPU-direct P2P. |
| XSched Level-2 host/device port | [Five-block results](workloads/xsched/raw/level2-device-policy-pair-20260909.buBjns/README.md), [canonical source rebuild](workloads/xsched/raw/canonical-tool-build-20260909.MnNeOe/README.md) | 15 cells; BPF/native service-p99 paired median +13.51%. Canonical host source now matches the measured reference's executable logic and builds; this is not a new timing run or original cuXtra reproduction on sm_120. |
| Hummingbird host/device | [Report](workloads/hummingbird/hostdev/results-performance-20260908.md) | Additional device path; keep negative and uncertain effects. |
| Full-record device-buffer layout | [Warp-contiguous SoA report](workloads/llama.cpp/observability_overhead/revision-rq4/results-full-record-soa-warp-20260909.md) | Different full-record payload experiment; does not replace the Table-1 cohort. |
| Trampoline plus map scaling | [Off-mode results](microbench/fig15-device/strict-warp-map-scaling/raw/off-scalability-20260908.d8sa7gog/RESULTS.md) | 240 timing samples plus hook counts; total callback/map cost must not be described as block-independent. |
| Stale-state | [Live results](workloads/stale-state-575/results-performance-gds-20260907.md) | Measured state delay and throughput, not merely the earlier harness. |
| P40 observability | [Submitted values](workloads/llama.cpp/observability_overhead/p40-submitted-table1.json) | Original 8/85%, 3/87%, 14/93% remain historical; no invented per-run variance. |

## Runtime reproduction

Start with the workload README/report above, then its build and run entrypoint.
Source code, small input files, logs and results belong in Git; downloaded
models, compiled libraries and regenerable disk-cache payloads do not. Cache
removal does not remove the run's result; the workload must regenerate it.

Most revision runs use RTX 5090, Linux 6.15.11, NVIDIA 575.57.08 and CUDA 12.9
(using the `575.57.08` branches `test-sched` / `revision/gpu-storage-decision-575`
of `eunomia-bpf/gpu_ext-kernel-modules`), while the pinned `kernel-module/nvidia-module`
submodule (`c4fd5655`, branch `port/nvidia-610.43.02`) holds the CI-built 610.43.02
transition-validator port referenced by [docs/revision-safety-design.md](docs/revision-safety-design.md).
Follow each record's source revisions; stock 575 alone does not provide all gpubpf hooks.
Resolve local model, bpftime, driver and workload-build locations anew. Never
signal a historical PID or load a module solely because an old log names it.

| Runtime | Build/source entry | Run record and current boundary |
| --- | --- | --- |
| Table 1 observability | [Runtime dependency map](docs/artifact/table1-runtime.md), [tool build](workloads/llama.cpp/observability_overhead/revision-rq4/raw/table1-component-build-20260909.jqAD9c/README.md), [fresh bpftime runtime build](workloads/llama.cpp/observability_overhead/revision-rq4/raw/runtime-published-build-20260909.IktLa7/README.md) | The tools built; agent and syscall-server also compiled from a new public-source checkout. No measurement cells were run. Fresh llama.cpp/model preparation and execution with the new runtime remain open. Keep the historical and paper-selected cohorts separate. |
| XSched Level-2 | [Component build instructions](workloads/xsched/level2-build/README.md), [runner instructions](workloads/xsched/level2/README.md) | The runner accepts explicit native/BPF server, HPF, guard-tool and HAL locations and now runs four matched arms. Its completed policy-port campaign is separate from the [single-cell native cuXtra bring-up](workloads/xsched/raw/level2-native-retabs-20260909.oJDCbU/README.md); the matched multi-arm native route comparison is complete at [five blocks x four arms, 20 cells, all engagement gates passing](workloads/xsched/raw/level2-native-route-20260910-082400/README.md). |
| LMCache write-budget storage | [Runtime guide](docs/artifact/lmcache-runtime.md), [published-source component build](workloads/lmcache-disk/raw/published-component-build-20260909.VqA85f/README.md) | Four storage components built in the independent GitHub checkout. The [25-cell commands](workloads/lmcache-disk/raw/gds-write-budget-575-20260907-five-block-02/run-plan.json) preserve the measured configuration; Python environment, modified-driver deployment and relocation remain separate runtime work. No performance cell was repeated. |
| MoE adaptive governor (575) | [Lane plan and protocol](workloads/moe-infinity/adaptive-prefetch/plan.md), [runner CLI](workloads/moe-infinity/run_adaptive_prefetch.py) | `dry-run` validates the protocol matrix CPU-only; `preflight` freezes goldens per arm; `run --preflight raw/adaptive-prefetch-575/preflight-20260910-s` executes the five paired blocks bound to that preflight. Verified on a 2026-09-10 detached checkout: `dry-run` output is byte-identical to the measured checkout and [scripts/artifact/reanalyze_adaptive.py](scripts/artifact/reanalyze_adaptive.py) reproduces every statistic from the committed raw subset with no GPU. A real GPU rerun additionally needs the extension rebuilt against a bpftime VM build (published entrypoint: [build_table1_runtime.sh](scripts/artifact/build_table1_runtime.sh), revision `eef8a51a`; feed its `build/` as `BPFTIME_ROOT`/`BPFTIME_BUILD` to `extension/moe_expert_policy.mk`, then run `moe_spec_admission_test` with an absolute `.bin` path) plus the staged 120B snapshot and `.venv` MoE install carried over from the [MoE runtime notes](workloads/moe-infinity/README.md). |

Build targets produce components; dated run records describe executions.
Neither should be presented as a tested fresh-machine installer unless that
complete path has actually been exercised.

On the shared experiment host, GPU runs and heavy builds coordinate with
`/tmp/gpubpf-revision-gpu0.lock` and `/tmp/gpubpf-revision-struct-ops.lock`.
Reanalysis above does not need a GPU or driver changes. Do not run all live
experiments concurrently on the same device or repeat completed cells merely
to fill optional diagnostics.

## Open items

- Extend portable CPU reanalysis beyond the five campaigns and
  two paper figures above; the complete paper is not yet a one-command rerun.
- Check fresh-checkout build/run instructions per workload; a successful
  recorded run is not yet proof that all local build dependencies are published.
- Recover the original agent-study transcripts from their author; present
  reports and new prompt templates do not replace them.
- Record manuscript/evidence discrepancies here without editing the paper:
  the current seven-panel English caption says medians generally, while POD's
  selected source reports operator means. Detailed artifact statistics must
  preserve the source estimator.
- Original cuXtra Level-2 on sm_120 now completes a
  [native resume bring-up cell](workloads/xsched/raw/level2-native-retabs-20260909.oJDCbU/README.md):
  six worker exits zero, 400 LC / 800 BE service records, and a resume
  launch in each BE process. The matched multi-arm campaign it left open
  is complete:
  [five blocks x four arms (20 cells, all engagement gates passing)](workloads/xsched/raw/level2-native-route-20260910-082400/README.md)
  on the reproducible nine-patch source install. The completed
  shared-actuator policy-port comparison remains a separate result. The
  earlier
  [constant-bank attempt](workloads/xsched/raw/level2-native-constant0-20260909.oAKEda/README.md)
  remains a failed CUDA 700 resume attempt, not a performance sample.
