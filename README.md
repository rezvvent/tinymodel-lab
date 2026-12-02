# TinyModel Lab

Profile neural networks, compare inference runtimes, and validate ONNX exports on your machine.

## Browser workbench

```bash
uv sync --locked --extra web
uv run --locked --extra web tinymodel serve
```

Open [127.0.0.1:8780](http://127.0.0.1:8780). Select an architecture, then set the batch size and weight seed. The same selection follows you through all three views.

| View | What you can do |
| --- | --- |
| Profile | Inspect parameter counts, tensor memory, sparsity, output shapes, and estimated Conv2d and Linear MACs. Select a compute bar to jump to its layer. |
| Benchmark | Measure PyTorch latency on CPU or an available accelerator. On CPU, compare PyTorch and ONNX Runtime with the same weights and input tensor. Download the run reports and raw latencies as JSON. |
| ONNX export | Choose an opset and batch mode, check numerical parity, and download the graph. |

The registry includes ResNet-18, MobileNetV3-Small, TinyConvNet, SimpleMLP, and MiniTransformer-Text. The browser uses reproducibly initialized weights and synthetic input tensors. Latencies come from timed inference. Accuracy requires a separate evaluation dataset.

The web server listens on loopback. Run reports and the latest ONNX download are held in the browser until reload. [Design system](DESIGN.md) · [Interactive design preview](design-preview.html)

## Command line

The Python library and CLI also install independently of the web extra.

```bash
uv sync --locked
uv run tinymodel list-models
uv run tinymodel hardware
uv run tinymodel profile --model resnet18 --details
uv run python examples/quickstart_resnet18.py
```

To record a pair of reports, use the same model, device, input shape, and batch size.

```bash
uv run tinymodel export-onnx --model resnet18 --output artifacts/resnet18.onnx
uv run tinymodel benchmark --model resnet18 --warmup 10 --runs 30 --json-out artifacts/pytorch.json
uv run tinymodel benchmark --onnx artifacts/resnet18.onnx --warmup 10 --runs 30 --json-out artifacts/onnx.json
uv run tinymodel compare --baseline artifacts/pytorch.json --optimized artifacts/onnx.json
```

The browser comparison exports the very same initialized model used for the PyTorch run. Use it when you need both runtimes measured together with one input tensor.

## Reading the results

- **Latency** is reported in milliseconds per batch. Warm-up passes are excluded from the distribution. p50 is the median, and p95 describes the tail.
- **Throughput** divides the batch size by mean latency. Run reports carry the input shape, warm-up and timed counts, and the hardware and library versions.
- **Memory** is observed process RSS for CPU and MPS runs. CUDA runs use peak allocated CUDA memory. The profile's model tensor size counts parameters and buffers separately from runtime memory.
- **Parity** measures the maximum absolute difference between ONNX Runtime and PyTorch outputs for the export verification input. The exporter checks the graph and applies a tolerance of `1e-4`.

### Recorded ResNet-18 run

This FP32 run was recorded on an 8-core Apple Silicon CPU using Python 3.12.5, PyTorch 2.14.1, and ONNX Runtime 1.31.0.

| Metric | PyTorch | ONNX Runtime |
| --- | ---: | ---: |
| Model size | 44.59 MiB | 44.57 MiB |
| p50 latency | 11.22 ms | 14.95 ms |
| Throughput | 89.1 samples/s | 66.8 samples/s |
| Maximum absolute error | Reference | 1.67e-06 |

## Project layout

| Path | Responsibility |
| --- | --- |
| [`tinymodel/models`](tinymodel/models) | Architecture registry and model wrappers |
| [`tinymodel/profiling`](tinymodel/profiling) | Parameters, sparsity, output shapes, and estimated compute |
| [`tinymodel/benchmarking`](tinymodel/benchmarking) | Hardware capture, timed inference, and report comparison |
| [`tinymodel/exporters`](tinymodel/exporters) | Graph export, checking, and ONNX Runtime execution |
| [`tinymodel/web`](tinymodel/web) | Optional FastAPI workbench and local browser assets |

```bash
uv run ruff check .
uv run pytest --cov=tinymodel
```

The core test suite covers model registration, structural profiling, inference timing, numerical parity, and the CLI. Quantization, pruning, and distillation are future work.

## License

[Apache License 2.0](LICENSE)
