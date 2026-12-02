"""Local web workbench for the TinyModel Lab profiling tools."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

from tinymodel.benchmarking.hardware import HardwareInfo
from tinymodel.benchmarking.metrics import BenchmarkComparison, BenchmarkReport
from tinymodel.benchmarking.runner import BenchmarkRunner
from tinymodel.exporters.onnx import ONNXExporter, ONNXModelWrapper
from tinymodel.models.base import ModelWrapper
from tinymodel.models.registry import default_registry
from tinymodel.profiling.profiler import ModelProfiler, ModelProfileReport
from tinymodel.utils.seed import seed_everything

STATIC = Path(__file__).with_name("static")
logger = logging.getLogger(__name__)


class ModelRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=80)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    batch_size: int = Field(default=1, ge=1, le=16)


class BenchmarkRequest(ModelRequest):
    mode: Literal["pytorch", "compare"] = "compare"
    device: Literal["cpu", "mps", "cuda"] = "cpu"
    warmup: int = Field(default=5, ge=0, le=50)
    runs: int = Field(default=30, ge=1, le=200)


class ExportRequest(ModelRequest):
    opset: Literal[17, 18, 19, 20] = 18
    dynamic_batch: bool = True


class Parity(BaseModel):
    verified: bool
    max_absolute_error: float


class RunResult(BaseModel):
    settings: BenchmarkRequest
    pytorch: BenchmarkReport
    onnx: BenchmarkReport | None = None
    parity: Parity | None = None
    comparison: BenchmarkComparison | None = None
    onnx_error: str | None = None


def _load_model(request: ModelRequest) -> ModelWrapper:
    if request.model_id not in default_registry.list_model_ids():
        raise HTTPException(404, "Choose a model from the registry.")
    seed_everything(request.seed)
    return default_registry.get(request.model_id)


def create_app() -> FastAPI:
    app = FastAPI(title="TinyModel Lab", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
    models = default_registry.list_models()
    hardware = HardwareInfo.capture()
    devices = ["cpu"]
    if hardware.mps_available:
        devices.append("mps")
    if hardware.cuda_available:
        devices.append("cuda")
    execution_lock = Lock()

    @contextmanager
    def run_job():
        # Global RNG and timing measurements require exclusive access to the runner.
        if not execution_lock.acquire(blocking=False):
            raise HTTPException(409, "The lab is running a job. Try again when it finishes.")
        try:
            yield
        finally:
            execution_lock.release()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/workbench")
    def workbench():
        return {"models": models, "hardware": hardware, "devices": devices}

    @app.post("/api/profile", response_model=ModelProfileReport)
    def profile(request: ModelRequest):
        with run_job():
            model = _load_model(request)
            return ModelProfiler().profile(model, batch_size=request.batch_size)

    @app.post("/api/benchmark", response_model=RunResult)
    def benchmark(request: BenchmarkRequest):
        if request.device not in devices:
            raise HTTPException(422, "This device is unavailable on the current host.")
        if request.mode == "compare" and request.device != "cpu":
            raise HTTPException(422, "Select CPU to compare with ONNX Runtime.")

        with run_job():
            model = _load_model(request)
            input_tensor = model.get_dummy_input(batch_size=request.batch_size)
            runner = BenchmarkRunner(hardware)
            settings = {
                "batch_size": request.batch_size,
                "num_warmup_runs": request.warmup,
                "num_benchmark_runs": request.runs,
                "input_tensor": input_tensor,
            }
            try:
                baseline = runner.benchmark_pytorch(model, device=request.device, **settings)
            except Exception as error:
                logger.exception("PyTorch run failed for %s", request.model_id)
                raise HTTPException(422, "PyTorch could not run this model with the selected settings.") from error

            result = RunResult(settings=request, pytorch=baseline)
            if request.mode == "pytorch":
                return result

            try:
                with TemporaryDirectory(prefix="tinymodel-benchmark-") as temporary:
                    path = Path(temporary) / "model.onnx"
                    exported = ONNXExporter().export(model, path, batch_size=request.batch_size)
                    result.parity = Parity(
                        verified=exported.verified,
                        max_absolute_error=exported.max_absolute_error_vs_torch,
                    )
                    runtime = ONNXModelWrapper(path, num_threads=hardware.torch_num_threads)
                    result.onnx = runner.benchmark_onnx(
                        runtime, input_shape=model.metadata.input_shape,
                        model_id=request.model_id, **settings,
                    )
                    result.comparison = BenchmarkComparison.compare(baseline, result.onnx)
            except Exception:
                logger.exception("ONNX Runtime run failed for %s", request.model_id)
                result.onnx_error = "ONNX Runtime did not complete. The PyTorch measurements are available."
            return result

    @app.post("/api/export")
    def export(request: ExportRequest):
        with run_job():
            model = _load_model(request)
            temporary = TemporaryDirectory(prefix="tinymodel-export-")
            target = Path(temporary.name) / f"{request.model_id}.onnx"
            try:
                result = ONNXExporter().export(
                    model, target, opset_version=request.opset, dynamic_batch=request.dynamic_batch,
                    batch_size=request.batch_size,
                )
            except Exception as error:
                temporary.cleanup()
                logger.exception("ONNX export failed for %s", request.model_id)
                raise HTTPException(422, "ONNX export failed. Try another opset or batch setting.") from error

        return FileResponse(
            target,
            media_type="application/octet-stream",
            filename=target.name,
            background=BackgroundTask(temporary.cleanup),
            headers={
                "Cache-Control": "no-store",
                "X-ONNX-Nodes": str(result.node_count),
                "X-ONNX-Verified": str(result.verified).lower(),
                "X-ONNX-Max-Error": str(result.max_absolute_error_vs_torch),
            },
        )

    return app
