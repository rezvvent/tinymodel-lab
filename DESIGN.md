# TinyModel Lab design system

## Workspace

TinyModel Lab is a local measurement tool for engineers comparing architectures and inference runtimes. The first screen gives a model's footprint, the layers driving compute, and access to a benchmark. Model, batch size, and seed stay in scope across Profile, Benchmark, and ONNX export.

Framed Sheet, seed `441802`, gives the model catalog and the top bar one pale blue-grey surface. The analysis sits on an inset white sheet. Teal connects the model mark, the active view, and measured data. IBM Plex Sans carries labels and tabular figures. IBM Plex Mono is reserved for model IDs, layer names, and tensor shapes.

The compute bars link directly to their layer rows. Their lengths come from the profiler's estimated MAC counts. The benchmark uses a filled median and an outlined p95 on a shared millisecond scale, with a neutral color for ONNX Runtime. Exact values appear in the table.

## Layout and controls

The 1440 px layout leaves 1204 px for the sheet after the 228 px model rail and 8 px outer inset. The sheet has 24 px inner margins and a 24 px panel gutter. At tablet width the model picker moves above the sheet. Phone layouts stack panels and retain all five layer fields in each row.

Focus rings use the data accent against the sheet. Buttons give short press feedback, and tabs and layer jumps respond without entrance motion. Reduced motion removes press transitions. Input limits appear in the numeric controls and are checked by the API.

| Before | After | Why |
| --- | --- | --- |
| Separate commands for model selection, profiling, and export | One model scope across three views | Keeps the selected architecture and input settings in view |
| Rich summary and a layer table | Compute shares linked to exact layer rows | Shows where to investigate the cost of the forward pass |
| Separate benchmark reports | Same-input runtime comparison with p50 and p95 bars | Connects the comparison to its conditions and exact values |
| Export result printed in the terminal | Validation status and the download in one panel | Places the error measurement beside its artifact |

## Content states

| State | Behavior |
| --- | --- |
| Loading | Retains the active view and any prior benchmark or export results while the job runs. The relevant control reports progress. |
| Empty | Profile, benchmark, and artifact sections give the next action. Missing numbers use a dash. |
| Error | Displays the endpoint error beside the action. Catalog and profile requests offer Retry. Benchmark and export forms retain their inputs. |
| Partial | Keeps the PyTorch report when ONNX Runtime fails and labels the missing comparison. |
| Success | Shows the measured values and the correct download action. |
| Permission | The workbench runs on loopback with a built-in model registry. Device availability and input compatibility are validated on submit. |

Netron's model inspection informed the jump from aggregate compute to its layer. Chrome DevTools' performance tables informed the separation of overview and exact measurements. Nsight Systems' profiling options informed the placement of run settings and measurement context. [Netron](https://github.com/lutzroeder/netron) · [Chrome DevTools Performance](https://developer.chrome.com/docs/devtools/performance/reference) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

[Tokens](design-tokens.json) · [Production CSS](tinymodel/web/static/lab.css) · [Interactive preview](design-preview.html)
