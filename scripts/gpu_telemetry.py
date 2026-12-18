"""Read-only, device-wide NVIDIA telemetry for a benchmark process.

NVML utilization is the percent of time active during a device-defined window
that can exceed the polling interval. Memory utilization cannot give DRAM bytes,
cache hit rates, or stall counts. Energy is cumulative since driver reload.
Only differences over a whole observation window are meaningful, and include
all work on the GPU, idle time, and power drawn during host processing.
"""

from __future__ import annotations

import ctypes as ct
import sys
import threading
import time


class _Utilization(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


class _Temperature(ct.Structure):
    _fields_ = [("version", ct.c_uint), ("sensor", ct.c_int), ("temperature", ct.c_int)]


class _NvmlDevice:
    """Subset of nvml.h needed for telemetry, loaded only when monitoring."""

    def __init__(self, index: int):
        if sys.platform == "win32":
            # LOAD_LIBRARY_SEARCH_SYSTEM32 keeps the driver lookup out of the working directory.
            self.lib = ct.CDLL("nvml.dll", winmode=0x800)
        else:
            self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.restype = ct.c_char_p
        self.handle = ct.c_void_p()
        self._call("nvmlInit_v2")
        try:
            self._call("nvmlDeviceGetHandleByIndex_v2", ct.c_uint(index), ct.byref(self.handle))
            self.name = self._text("nvmlDeviceGetName")
            self.uuid = self._text("nvmlDeviceGetUUID")
        except BaseException:
            self.close()
            raise

    def _check(self, name: str, code: int) -> None:
        if code:
            reason = self.lib.nvmlErrorString(code).decode("utf-8", errors="replace")
            raise RuntimeError(f"{name} failed ({code}): {reason}")

    def _call(self, name: str, *args) -> None:
        self._check(name, getattr(self.lib, name)(*args))

    def _text(self, name: str) -> str:
        buf = ct.create_string_buffer(128)
        self._call(name, self.handle, buf, ct.sizeof(buf))
        return buf.value.decode("utf-8")

    def _uint(self, name: str, *args: int) -> int:
        value = ct.c_uint()
        self._call(name, self.handle, *args, ct.byref(value))
        return value.value

    def _temperature(self) -> int:
        if not hasattr(self.lib, "nvmlDeviceGetTemperatureV"):
            return self._uint("nvmlDeviceGetTemperature", 0)
        # NVML_STRUCT_VERSION(Temperature, 1), NVML_TEMPERATURE_GPU.
        value = _Temperature(ct.sizeof(_Temperature) | (1 << 24), 0, 0)
        self._call("nvmlDeviceGetTemperatureV", self.handle, ct.byref(value))
        return value.temperature

    def _energy(self) -> int | None:
        fn = getattr(self.lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        if fn is None:
            return None
        value = ct.c_ulonglong()
        status = fn(self.handle, ct.byref(value))
        if status == 3:  # NVML_ERROR_NOT_SUPPORTED
            return None
        self._check("nvmlDeviceGetTotalEnergyConsumption", status)
        return value.value

    def read(self) -> dict:
        utilization = _Utilization()
        self._call("nvmlDeviceGetUtilizationRates", self.handle, ct.byref(utilization))
        return {
            "graphics_mhz": self._uint("nvmlDeviceGetClockInfo", 0),  # NVML_CLOCK_GRAPHICS
            "memory_mhz": self._uint("nvmlDeviceGetClockInfo", 2),  # NVML_CLOCK_MEM
            "temperature_c": self._temperature(),
            "power_w": self._uint("nvmlDeviceGetPowerUsage") / 1000,
            "gpu_util_pct": utilization.gpu,
            "memory_util_pct": utilization.memory,
            "energy_mj": self._energy(),
        }

    def close(self) -> None:
        self._call("nvmlShutdown")


class GpuTelemetry:
    """Bracket a run with synchronous samples and poll NVML in between.

    Read samples after leaving the context. time_ns is Unix time at the
    midpoint of the host queries. read_duration_ns covers the query group.
    Compare vulkan_uuid with the export before associating the two streams.
    """

    def __init__(self, device: int = 0, interval_ms: int = 50):
        if type(device) is not int or not 0 <= device <= 0xFFFFFFFF:
            raise ValueError("device must be an unsigned 32-bit NVML index")
        if type(interval_ms) is not int or interval_ms <= 0:
            raise ValueError("interval_ms must be a positive integer")
        self.device = device
        self.interval_ms = interval_ms
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def vulkan_uuid(self) -> str:
        return self.uuid.removeprefix("GPU-").replace("-", "").lower()

    def _sample(self) -> None:
        start = time.time_ns()
        data = self._sensor.read()
        end = time.time_ns()
        stamp = (start + end) // 2
        if end < start or (self.samples and stamp <= self.samples[-1]["time_ns"]):
            raise RuntimeError("System clock changed during GPU telemetry collection")
        self.samples.append({"time_ns": stamp, "read_duration_ns": end - start, **data})

    def _poll(self, deadline: float) -> None:
        try:
            while not self._stop.wait(max(0.0, deadline - time.monotonic())):
                self._sample()
                deadline += self.interval_ms / 1000
                if deadline <= time.monotonic():
                    # Skip missed samples instead of issuing a burst of queries.
                    deadline = time.monotonic() + self.interval_ms / 1000
        except Exception as exc:
            self._failure = exc

    def __enter__(self) -> GpuTelemetry:
        if self._thread is not None:
            raise RuntimeError("GPU telemetry already running")
        self._sensor = _NvmlDevice(self.device)
        try:
            self.name = self._sensor.name
            self.uuid = self._sensor.uuid
            self.samples = []
            self._failure: Exception | None = None
            self._stop.clear()
            deadline = time.monotonic() + self.interval_ms / 1000
            self._sample()
            worker = threading.Thread(target=self._poll, args=(deadline,), name="nvml-poller")
            worker.start()
            self._thread = worker
            return self
        except BaseException:
            self._sensor.close()
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        self._thread.join()
        self._thread = None
        try:
            if self._failure is not None:
                raise RuntimeError("GPU telemetry polling failed") from self._failure
            if exc_type is None:
                self._sample()
        finally:
            self._sensor.close()
