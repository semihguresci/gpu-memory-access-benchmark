from __future__ import annotations

import ctypes as ct
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpu_telemetry import GpuTelemetry, _NvmlDevice


class GpuTelemetryTests(unittest.TestCase):
    def test_bad_arguments_are_rejected_before_driver_load(self):
        for args in ({"device": -1}, {"device": 2**32}, {"interval_ms": 0}, {"interval_ms": 1.5}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                GpuTelemetry(**args)

    def test_two_samples_bracket_a_short_run_with_midpoints_and_identity(self):
        device = Mock(uuid="GPU-AAAABBBB-1111-2222-3333-444455556666")
        device.name = "Example GPU"
        device.read.side_effect = [{"graphics_mhz": 1000}, {"graphics_mhz": 1200}]
        with patch("gpu_telemetry._NvmlDevice", return_value=device) as make_device, \
                patch("gpu_telemetry.time.time_ns", side_effect=[100, 120, 200, 230]):
            with GpuTelemetry(device=2, interval_ms=60000) as monitor:
                self.assertEqual(len(monitor.samples), 1)
                self.assertEqual(monitor.name, device.name)
                self.assertEqual(monitor.vulkan_uuid, "aaaabbbb111122223333444455556666")
        make_device.assert_called_once_with(2)
        device.close.assert_called_once()
        self.assertEqual(monitor.samples, [
            {"time_ns": 110, "read_duration_ns": 20, "graphics_mhz": 1000},
            {"time_ns": 215, "read_duration_ns": 30, "graphics_mhz": 1200},
        ])

    def test_background_read_errors_propagate_and_shutdown(self):
        observed = threading.Event()

        def read():
            if threading.current_thread() is threading.main_thread():
                return {}
            observed.set()
            raise RuntimeError("Device lost")

        device = Mock()
        device.read.side_effect = read
        with patch("gpu_telemetry._NvmlDevice", return_value=device):
            with self.assertRaisesRegex(RuntimeError, "polling failed") as raised:
                with GpuTelemetry(interval_ms=5):
                    self.assertTrue(observed.wait(timeout=2))
        self.assertEqual(str(raised.exception.__cause__), "Device lost")
        device.close.assert_called_once()

    def test_clock_reversal_and_failed_workload_both_close_the_device(self):
        device = Mock()
        device.read.return_value = {}
        with patch("gpu_telemetry._NvmlDevice", return_value=device):
            with patch("gpu_telemetry.time.time_ns", side_effect=[100, 90]):
                with self.assertRaisesRegex(RuntimeError, "clock changed"):
                    with GpuTelemetry():
                        self.fail("Clock reversal should prevent context entry")
            with self.assertRaisesRegex(ValueError, "Benchmark failed"):
                with GpuTelemetry():
                    raise ValueError("Benchmark failed")
        self.assertEqual(device.close.call_count, 2)

    def test_native_units_and_optional_64_bit_energy(self):
        def set_value(value):
            def write(*args):
                ct.cast(args[-1], ct.POINTER(type(value)))[0] = value
                return 0
            return write

        lib = Mock()
        lib.nvmlInit_v2.return_value = 0
        lib.nvmlDeviceGetHandleByIndex_v2.return_value = 0
        lib.nvmlDeviceGetName.return_value = 0
        lib.nvmlDeviceGetUUID.return_value = 0
        lib.nvmlDeviceGetUtilizationRates.side_effect = set_value((ct.c_uint * 2)(86, 21))
        lib.nvmlDeviceGetClockInfo.side_effect = lambda h, d, p: set_value(ct.c_uint({0: 1605, 2: 7750}[d]))(p)
        lib.nvmlDeviceGetTemperatureV.side_effect = set_value((ct.c_int * 3)(12 | (1 << 24), 0, 40))
        lib.nvmlDeviceGetPowerUsage.side_effect = set_value(ct.c_uint(59842))
        lib.nvmlDeviceGetTotalEnergyConsumption.side_effect = set_value(ct.c_ulonglong(2**40))
        lib.nvmlShutdown.return_value = 0
        with patch("gpu_telemetry.ct.CDLL", return_value=lib):
            device = _NvmlDevice(0)
            self.assertEqual(device.read(), {
                "graphics_mhz": 1605, "memory_mhz": 7750, "temperature_c": 40,
                "power_w": 59.842, "gpu_util_pct": 86, "memory_util_pct": 21, "energy_mj": 2**40,
            })
            lib.nvmlDeviceGetTotalEnergyConsumption.side_effect = None
            lib.nvmlDeviceGetTotalEnergyConsumption.return_value = 3
            self.assertIsNone(device.read()["energy_mj"])
            device.close()
        lib.nvmlShutdown.assert_called_once()

    def test_failed_handle_lookup_after_init_balances_shutdown(self):
        lib = Mock()
        lib.nvmlInit_v2.return_value = 0
        lib.nvmlDeviceGetHandleByIndex_v2.return_value = 2
        lib.nvmlErrorString.return_value = b"Invalid Argument"
        lib.nvmlShutdown.return_value = 0
        with patch("gpu_telemetry.ct.CDLL", return_value=lib):
            with self.assertRaisesRegex(RuntimeError, "Invalid Argument"):
                _NvmlDevice(19)
        lib.nvmlShutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()
