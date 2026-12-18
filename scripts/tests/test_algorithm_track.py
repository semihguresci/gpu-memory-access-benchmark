from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_algorithm_track import add_ceiling, summarize


INFERENCE = "55_neural_network_inference"
REDUCTION = "21_parallel_reduction"


def export(experiment_id, rows, iterations, scratch):
    return {
        "metadata": {
            "experiment_id": experiment_id, "timed_iterations": iterations, "warmup_iterations": 1,
            "row_count": len(rows), "result_count": len(rows) // iterations,
            "scratch_bytes_by_experiment": {experiment_id: scratch}, "gpu_timestamps_supported": True,
            "gpu_name": "Test GPU", "driver_version": "123", "gpu_device_uuid": "10" * 16,
            "exported_at_utc": "2026-12-18T12:00:00Z", "measurement_revision": "2026-12-12-benchmark-integrity",
        },
        "rows": rows,
    }


def sample(experiment_id, name, n, dispatches, iteration, ms, byte_count, notes):
    return {
        "experiment_id": experiment_id, "variant": name, "problem_size": n, "dispatch_count": dispatches,
        "iteration": iteration, "gpu_ms": ms, "end_to_end_ms": ms + 0.1, "correctness_pass": True,
        "throughput": n * 1000 / ms, "gbps": byte_count / (ms * 1e6), "notes": notes,
    }


def inference_export():
    # A 64 KiB budget selects 132 samples for both encodings.
    rows = []
    for variant, baseline, bytes_per_sample, median in (
        ("fp32_split", "fp32_split", 12736, 0.12),
        ("fp32_fused", "fp32_split", 12480, 0.06),
        ("fp16_split", "fp32_split", 9664, 0.04),
        ("fp16_fused", "fp16_split", 9408, 0.01),
    ):
        precision, activation = variant.split("_")
        live = 65280 if precision == "fp32" else 62208
        groups = [17, 17, 9] if activation == "split" else [17, 9]
        traffic = bytes_per_sample * 132
        notes = (
            f"baseline={baseline};scratch_size_bytes=65536;live_payload_bytes={live};allocated_bytes={live};"
            f"workspace_bytes=16896;output_words=2112;estimated_global_total_bytes={traffic};useful_flops=405504;"
            "gbps_basis=estimated_source_level_storage_buffer_bytes;throughput_basis=logical_items_per_complete_operation;"
            "gpu_time_scope=dispatches_and_dependencies;oracle=reference_complement_then_full_bitwise_check;"
        )
        for i, count in enumerate(groups):
            notes += f"pass{i}_local=256x1x1;pass{i}_groups={count}x1x1;pass{i}_shared_bytes=0;"
        notes += (f"batch=132;input_width=32;hidden_width=32;logits=16;weights={precision};"
                  f"accumulator=fp32;relu={activation};seed=5501")
        for iteration, factor in enumerate((1.5, 0.5)):
            rows.append(sample(INFERENCE, variant, 132, len(groups), iteration, median * factor, traffic, notes))
    return export(INFERENCE, rows, 2, 65536)


class AlgorithmSummaryTests(unittest.TestCase):
    def test_packed_split_is_both_a_comparison_and_a_baseline(self):
        payload = inference_export()
        payload["rows"].reverse()
        rows = summarize(payload, INFERENCE)
        self.assertEqual(len(rows), 4)
        cases = {row["variant"]: row for row in rows}
        for name, baseline, speedup in (
            ("fp32_split", "fp32_split", 1), ("fp32_fused", "fp32_split", 2),
            ("fp16_split", "fp32_split", 3), ("fp16_fused", "fp16_split", 4),
        ):
            self.assertEqual(cases[name]["baseline"], baseline)
            self.assertAlmostEqual(cases[name]["speedup"], speedup)
        fused = cases["fp16_fused"]
        self.assertEqual(fused["samples"], 2)
        self.assertAlmostEqual(fused["median_gpu_ms"], 0.01)
        self.assertAlmostEqual(fused["p95_gpu_ms"], 0.0145)
        self.assertAlmostEqual(fused["measured_gitems_s"], 0.0132)
        self.assertAlmostEqual(fused["useful_gflops"], 40.5504)
        self.assertAlmostEqual(fused["estimated_request_gbps"], 124.1856)
        self.assertEqual(fused["ideal_reuse_bytes"], 4 * 132 * 48 + 3072)
        self.assertEqual(cases["fp32_split"]["ideal_reuse_bytes"], 4 * 132 * 48 + 6144)
        self.assertAlmostEqual(fused["flops_per_requested_byte"], 3072 / 9408)

    def test_reduction_counts_timed_reset_and_both_sides_of_each_atomic(self):
        rows = []
        for variant, atomic_bytes, levels, shared in (("global_atomic", 1048572, 0, 0), ("shared_tree", 4096, 8, 1024)):
            notes = (
                f"host_read_dependency=transfer_to_host_in_readback_stage;reduction_strategy={variant};"
                f"workgroup_size=256;staged_reduction_levels={levels};group_count_x=1024;input_elements=262143;"
                f"input_bytes=1048572;output_bytes=4;logical_bytes_touched=1048576;estimated_atomic_bytes={atomic_bytes};"
                f"shared_bytes_per_workgroup={shared};output_reset_included_in_dispatch=true;"
                "problem_size_rounded_from_capacity=true"
            )
            # The original GB/s field uses logical bytes only.
            rows.append(sample(REDUCTION, variant, 262143, 1, 0, 0.01, 1048576, notes))
        cases = summarize(export(REDUCTION, rows, 1, 32 << 20), REDUCTION)
        requests = {row["variant"]: row["estimated_request_bytes"] for row in cases}
        self.assertEqual(requests, {"global_atomic": 3145720, "shared_tree": 1056768})
        for row in cases:
            self.assertEqual(row["useful_flops"], 0)
            self.assertEqual(row["p95_gpu_ms"], row["median_gpu_ms"])

    def test_failed_malformed_or_inconsistent_rows_are_rejected(self):
        for field, value in (
            ("correctness_pass", False), ("gpu_ms", math.nan), ("gpu_ms", 0), ("problem_size", -1),
            ("iteration", 1), ("variant", "unknown"), ("gbps", 1), ("throughput", 1),
        ):
            with self.subTest(field=field, value=value):
                payload = inference_export()
                payload["rows"][0][field] = value
                with self.assertRaises(ValueError):
                    summarize(payload, INFERENCE)

    def test_missing_iteration_or_entire_variant_is_rejected(self):
        for removed in (1, 2):
            with self.subTest(removed=removed):
                payload = inference_export()
                del payload["rows"][-removed:]
                payload["metadata"]["row_count"] -= removed
                payload["metadata"]["result_count"] -= removed // 2
                with self.assertRaises(ValueError):
                    summarize(payload, INFERENCE)

    def test_missing_declared_iteration_count_is_rejected(self):
        payload = inference_export()
        del payload["metadata"]["timed_iterations"]
        with self.assertRaises(ValueError):
            summarize(payload, INFERENCE)
        payload["metadata"]["timed_iterations"] = None
        with self.assertRaises(ValueError):
            summarize(payload, INFERENCE)

    def test_missing_or_malformed_work_model_is_rejected(self):
        for value in (None, {}, "", "baseline=fp32_split;useful_flops=405504"):
            with self.subTest(value=value):
                payload = inference_export()
                for row in payload["rows"][:2]:
                    if value is None:
                        del row["notes"]
                    else:
                        row["notes"] = value
                with self.assertRaises(ValueError):
                    summarize(payload, INFERENCE)

    def test_inconsistent_or_invalid_work_notes_are_rejected(self):
        for original, replacement in (
            ("baseline=fp16_split", "baseline=fp32_split"),
            ("live_payload_bytes=62208", "live_payload_bytes=65537"),
            ("seed=5501", "seed=1000"),
            ("scratch_size_bytes=65536", "scratch_size_bytes=65537"),
            ("useful_flops=405504", "useful_flops=405505"),
            ("useful_flops=405504", "useful_flops=invalid"),
            ("gbps_basis=estimated_source_level_storage_buffer_bytes", "gbps_basis=physical"),
        ):
            with self.subTest(replacement=replacement):
                payload = inference_export()
                for row in payload["rows"][-2:]:
                    row["notes"] = row["notes"].replace(original, replacement)
                with self.assertRaises(ValueError):
                    summarize(payload, INFERENCE)

    def test_configuration_changes_between_iterations_are_rejected(self):
        payload = inference_export()
        payload["rows"][0]["notes"] = payload["rows"][0]["notes"].replace("seed=5501", "seed=1000")
        with self.assertRaises(ValueError):
            summarize(payload, INFERENCE)


class AlgorithmCeilingTests(unittest.TestCase):
    def test_streaming_bound_and_add_only_peak_use_decimal_units(self):
        row = dict(experiment_id="49_vector_addition", problem_size=1_000_000, median_gpu_ms=0.1,
                   estimated_request_bytes=12_000_000, ideal_reuse_bytes=12_000_000, useful_flops=1_000_000)
        bandwidth = add_ceiling(row, 60, 200)
        self.assertAlmostEqual(bandwidth["streaming_model_ms"], 0.2)
        self.assertAlmostEqual(bandwidth["streaming_ceiling_gitems_s"], 5)
        self.assertAlmostEqual(bandwidth["measured_over_streaming_model"], 2)
        adds = add_ceiling(row, 600, 20)
        self.assertAlmostEqual(adds["streaming_model_ms"], 0.1)
        affine = add_ceiling(dict(row, experiment_id="50_saxpy", useful_flops=32_000_000), 600, 20)
        self.assertAlmostEqual(affine["streaming_model_ms"], 1.6)

    def test_reuse_model_retains_the_compute_bound(self):
        row = dict(experiment_id="51_matrix_multiplication", problem_size=262144, median_gpu_ms=0.1,
                   estimated_request_bytes=269484032, ideal_reuse_bytes=1572864, useful_flops=67108864)
        model = add_ceiling(row, 100, 1000)
        self.assertAlmostEqual(model["streaming_model_ms"], 2.69484032)
        self.assertAlmostEqual(model["ideal_reuse_model_ms"], 0.067108864)
        self.assertAlmostEqual(model["ideal_reuse_ceiling_gitems_s"], 1000 / 256)

    def test_invalid_peaks_are_rejected(self):
        for invalid in (0, -1, math.nan, math.inf):
            for rates in ((invalid, 10), (10, invalid)):
                with self.subTest(rates=rates), self.assertRaises(ValueError):
                    add_ceiling({}, *rates)


if __name__ == "__main__":
    unittest.main()
