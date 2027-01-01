# docs/

For current paper-to-data links, completed experiments and reproduction
commands, start with the repository [artifact guide](../ARTIFACT.md).
This directory index describes where documents live, not completion status.
The manuscript submodule is kept separate from artifact maintenance.

- [artifact/](artifact/README.md) — reproduction navigation, CPU commands and runtime dependencies
- `paper/` — ASPLOS '27 camera-ready paper source (submodule → [`yunwei37/gpu-ext-paper`](https://github.com/yunwei37/gpu-ext-paper), pinned at `5df29694`)
- `paper-material/` — reference papers (MSched, XRP, etc.)
- `resubmission-v2/` — SOSP resubmission drafts and analysis
- `eval/` — evaluation reports and agent case study
  - `agent/` — AI-assisted exploration analysis (q1-q6)
  - `multi-tenant-*/` — multi-tenant scheduling/memory reports
  - `suggestions/` — evaluation design notes
- `experiment/` — experiment infrastructure, profiling, verification
  - `plans/` — implementation plans (cross-block, preempt, xcoord, msched)
  - `plans/archived/` — superseded plan versions
- `driver_docs/` — NVIDIA UVM driver analysis
- `presentation/` — slide decks (LPC, GPU MODE)
