
from __future__ import annotations

import csv
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import torch


@dataclass
class RuntimeRecord:
    timestamp: str
    experiment_id: str
    phase: str
    event: str
    epoch: Optional[int]
    step: Optional[int]
    duration_sec: float
    peak_gpu_memory_mb: Optional[float]
    allocated_gpu_memory_mb: Optional[float]
    reserved_gpu_memory_mb: Optional[float]
    layer_count: Optional[int]
    visual_token_count: Optional[int]
    batch_size: Optional[int]
    flow_steps: Optional[int]
    device: str
    status: str
    message: str


class RuntimeLogger:
    """
    Lite-Pi0.5 runtime logger.

    Records:
      - Training step duration
      - Data loading / preprocessing duration
      - VLM forward duration
      - Action expert duration
      - Flow matching duration
      - End-to-end inference duration
      - Total program duration
      - CUDA memory statistics

    CSV output is append-only by default.
    """

    CSV_FIELDS = [
        "timestamp",
        "experiment_id",
        "phase",
        "event",
        "epoch",
        "step",
        "duration_sec",
        "peak_gpu_memory_mb",
        "allocated_gpu_memory_mb",
        "reserved_gpu_memory_mb",
        "layer_count",
        "visual_token_count",
        "batch_size",
        "flow_steps",
        "device",
        "status",
        "message",
    ]

    def __init__(
        self,
        log_dir: str | Path = "logs",
        filename: str = "runtime_log.csv",
        experiment_id: Optional[str] = None,
        device: Optional[str | torch.device] = None,
        layer_count: Optional[int] = None,
        visual_token_count: Optional[int] = None,
        batch_size: Optional[int] = None,
        flow_steps: Optional[int] = None,
        append: bool = True,
        synchronize_cuda: bool = True,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.log_dir / filename
        self.experiment_id = (
            experiment_id
            or datetime.now().strftime("lite_pi05_%Y%m%d_%H%M%S")
        )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.synchronize_cuda = synchronize_cuda

        self.layer_count = layer_count
        self.visual_token_count = visual_token_count
        self.batch_size = batch_size
        self.flow_steps = flow_steps

        self._lock = threading.Lock()
        self._program_start = time.perf_counter()
        self._closed = False

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        file_exists = self.csv_path.exists()
        file_has_content = file_exists and self.csv_path.stat().st_size > 0

        mode = "a" if append else "w"

        with self.csv_path.open(
            mode,
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=self.CSV_FIELDS,
            )

            if not append or not file_has_content:
                writer.writeheader()

    def _cuda_sync(self) -> None:
        if (
            self.synchronize_cuda
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            torch.cuda.synchronize(self.device)

    def _get_memory_stats(self) -> tuple[
        Optional[float],
        Optional[float],
        Optional[float],
    ]:
        if (
            self.device.type != "cuda"
            or not torch.cuda.is_available()
        ):
            return None, None, None

        peak = torch.cuda.max_memory_allocated(self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        reserved = torch.cuda.memory_reserved(self.device)

        mib = 1024.0 * 1024.0

        return (
            peak / mib,
            allocated / mib,
            reserved / mib,
        )

    def _make_record(
        self,
        phase: str,
        event: str,
        duration_sec: float,
        epoch: Optional[int] = None,
        step: Optional[int] = None,
        status: str = "ok",
        message: str = "",
        layer_count: Optional[int] = None,
        visual_token_count: Optional[int] = None,
        batch_size: Optional[int] = None,
        flow_steps: Optional[int] = None,
    ) -> RuntimeRecord:
        peak, allocated, reserved = self._get_memory_stats()

        return RuntimeRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            experiment_id=self.experiment_id,
            phase=phase,
            event=event,
            epoch=epoch,
            step=step,
            duration_sec=float(duration_sec),
            peak_gpu_memory_mb=peak,
            allocated_gpu_memory_mb=allocated,
            reserved_gpu_memory_mb=reserved,
            layer_count=(
                layer_count
                if layer_count is not None
                else self.layer_count
            ),
            visual_token_count=(
                visual_token_count
                if visual_token_count is not None
                else self.visual_token_count
            ),
            batch_size=(
                batch_size
                if batch_size is not None
                else self.batch_size
            ),
            flow_steps=(
                flow_steps
                if flow_steps is not None
                else self.flow_steps
            ),
            device=str(self.device),
            status=status,
            message=message,
        )

    def log(
        self,
        phase: str,
        event: str,
        duration_sec: float,
        epoch: Optional[int] = None,
        step: Optional[int] = None,
        status: str = "ok",
        message: str = "",
        **config: Any,
    ) -> None:
        if self._closed:
            raise RuntimeError("RuntimeLogger is already closed.")

        record = self._make_record(
            phase=phase,
            event=event,
            duration_sec=duration_sec,
            epoch=epoch,
            step=step,
            status=status,
            message=message,
            **config,
        )

        with self._lock:
            with self.csv_path.open(
                "a",
                newline="",
                encoding="utf-8",
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=self.CSV_FIELDS,
                )
                writer.writerow(asdict(record))
                f.flush()

    @contextmanager
    def measure(
        self,
        phase: str,
        event: str,
        epoch: Optional[int] = None,
        step: Optional[int] = None,
        **config: Any,
    ) -> Iterator[None]:
        """
        Usage:

            with logger.measure("model", "vlm_forward"):
                output = model(images)

        CUDA synchronization is performed before and after timing.
        """
        self._cuda_sync()
        start = time.perf_counter()
        status = "ok"
        message = ""

        try:
            yield
        except Exception as exc:
            status = "error"
            message = repr(exc)
            raise
        finally:
            self._cuda_sync()
            elapsed = time.perf_counter() - start

            self.log(
                phase=phase,
                event=event,
                duration_sec=elapsed,
                epoch=epoch,
                step=step,
                status=status,
                message=message,
                **config,
            )

    def log_training_step(
        self,
        duration_sec: float,
        epoch: int,
        step: int,
        status: str = "ok",
        message: str = "",
    ) -> None:
        self.log(
            phase="training",
            event="train_step",
            duration_sec=duration_sec,
            epoch=epoch,
            step=step,
            status=status,
            message=message,
        )

    def log_inference(
        self,
        duration_sec: float,
        step: Optional[int] = None,
        status: str = "ok",
        message: str = "",
    ) -> None:
        self.log(
            phase="inference",
            event="observation_to_action",
            duration_sec=duration_sec,
            step=step,
            status=status,
            message=message,
        )

    def log_program_total(self, status: str = "ok") -> None:
        self._cuda_sync()
        elapsed = time.perf_counter() - self._program_start

        self.log(
            phase="system",
            event="total_runtime",
            duration_sec=elapsed,
            status=status,
        )

    def close(self, status: str = "ok") -> None:
        if self._closed:
            return

        self.log_program_total(status=status)
        self._closed = True

    def __enter__(self) -> "RuntimeLogger":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        status = "error" if exc_type is not None else "ok"
        self.close(status=status)


if __name__ == "__main__":
    logger = RuntimeLogger(
        log_dir="logs",
        filename="runtime_log.csv",
        experiment_id="lite_pi05_smoke_test",
        layer_count=16,
        visual_token_count=64,
        batch_size=1,
        flow_steps=10,
    )

    try:
        with logger.measure("preprocessing", "image_preprocessing"):
            time.sleep(0.05)

        with logger.measure("model", "vlm_forward"):
            time.sleep(0.10)

        with logger.measure("model", "action_expert"):
            time.sleep(0.08)

        with logger.measure("inference", "flow_matching"):
            time.sleep(0.12)

        logger.log_inference(duration_sec=0.30, step=1)

    finally:
        logger.close()

    print(f"Runtime log saved to: {logger.csv_path.resolve()}")
