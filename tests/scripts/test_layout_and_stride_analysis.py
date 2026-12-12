from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]


def load_analyzer(experiment: str):
    source = next((ROOT / "experiments" / experiment / "scripts").glob("analyze_*.py"))
    spec = importlib.util.spec_from_file_location(source.stem, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LayoutAndStrideAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = load_analyzer("08_std430_std140_packed")
        cls.stride = load_analyzer("11_coalesced_vs_strided")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name) / "benchmark_results.json"

    def write_run(self, rows, iterations=1):
        payload = {"metadata": {"timed_iterations": iterations}, "rows": rows}
        self.source.write_text(json.dumps(payload), encoding="utf-8")
        return self.source

    @staticmethod
    def row(experiment, variant, notes, gbps):
        return {
            "experiment_id": experiment,
            "variant": variant,
            "problem_size": 1024,
            "dispatch_count": 1,
            "iteration": 0,
            "gpu_ms": 1.0,
            "end_to_end_ms": 2.0,
            "throughput": 1024000.0,
            "gbps": gbps,
            "correctness_pass": True,
            "notes": notes,
        }

    def test_record_fraction_is_independent_of_payload_bandwidth(self):
        strides = {"packed": 64, "std430": 80, "std140": 112}
        rows = [self.row(
            self.layout.EXPERIMENT_ID, variant,
            f"logical_bytes_per_particle=64;storage_bytes_per_particle={stride};"
            f"alignment_waste_ratio={(stride - 64) / 64}", 0.131072,
        ) for variant, stride in strides.items()]
        frame, _ = self.layout._load_rows(self.write_run(rows))
        summary = self.layout._build_summary(frame)
        overview = self.layout._build_layout_overview(summary).set_index("variant")
        for variant, stride in strides.items():
            self.assertAlmostEqual(overview.loc[variant, "record_payload_fraction"], 64 / stride)
            self.assertAlmostEqual(overview.loc[variant, "useful_gbps_at_largest_size"], 0.131072)
        self.assertNotIn("useful_bandwidth_ratio_median", summary)

    def stride_rows(self):
        return [self.row(
            self.stride.EXPERIMENT_ID, f"stride_{stride}",
            f"stride={stride};destination_stride=1;logical_elements=1024;source_span_bytes={4096 * stride};"
            "destination_span_bytes=4096;scratch_size_bytes=524288;bytes_per_logical_element=8", 0.008192,
        ) for stride in (1, 2, 4, 8, 16, 32, 64)]

    def test_only_source_span_scales_with_stride(self):
        frame, _ = self.stride._load_frame(self.write_run(self.stride_rows()))
        footprint = self.stride._build_footprint(self.stride._build_summary(frame)).set_index("stride")
        self.assertEqual(footprint.loc[1, "span_multiplier"], 1.0)
        self.assertEqual(footprint.loc[64, "span_multiplier"], 32.5)
        self.assertEqual(footprint.loc[64, "total_span_bytes"], 65 * 4096)
        self.assertEqual(footprint.loc[64, "scratch_size_bytes"], 524288)

    def test_incomplete_or_incomparable_stride_sweeps_are_rejected(self):
        rows = self.stride_rows()
        scattered = rows[-1] | {"notes": rows[-1]["notes"].replace("destination_stride=1", "destination_stride=64")}
        for invalid in (rows[:-1], rows[:-1] + [rows[0]], rows[:-1] + [scattered]):
            with self.subTest(last=invalid[-1]), self.assertRaisesRegex(ValueError, "stride"):
                self.stride._load_frame(self.write_run(invalid))
        with self.assertRaisesRegex(ValueError, "stride"):
            self.stride._load_frame(self.write_run(rows * 2, iterations=2))
