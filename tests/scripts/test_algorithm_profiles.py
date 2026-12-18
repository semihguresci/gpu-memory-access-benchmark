from collections import Counter
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "gpu_scaling"))
import analyze_profiles as analysis
import particle_test
from run_algorithm_profiles import BUDGETS, plan, validate


class ProfileTests(unittest.TestCase):
    def test_randomized_blocks_keep_each_size_once(self):
        order = list(particle_test.schedule())
        self.assertEqual(len(order), 36)
        for i in range(1, 13):
            entries = [(p, n) for block, p, n in order if block == i]
            self.assertEqual([p for p, n in entries], [1, 2, 3])
            self.assertEqual({n for p, n in entries}, {262144, 1048576, 4194304})

    def test_two_sided_randomization_and_holm_adjustment(self):
        self.assertEqual(particle_test.exact_p([1] * 12), 2 / 4096)
        self.assertEqual(particle_test.exact_p([-1, 1, -1, 1]), 1)
        self.assertEqual(particle_test.exact_p([0, 0, 0, 0]), 1)
        self.assertEqual(particle_test.holm([0.06, 0.01, 0.01, 0.99]), [0.12, 0.04, 0.04, 0.99])

    def test_balanced_size_order_within_each_direction(self):
        for number in BUDGETS:
            entries = list(plan(number))
            pairs = Counter((run % 2, size) for run, size, _ in entries[::2])
            self.assertEqual(len(pairs), 4)
            self.assertEqual(len(set(pairs.values())), 1)
            for (run, first, _), (other, second, _) in zip(entries[::2], entries[1::2]):
                self.assertEqual(run, other)
                self.assertNotEqual(first, second)

    def test_payback_requires_strict_improvement(self):
        self.assertEqual(analysis.first_win(0.3, 0.1), 4)
        self.assertEqual(analysis.first_win(0, 0.001), 1)
        self.assertEqual(analysis.first_win(2.2, 1), 3)
        self.assertIsNone(analysis.first_win(0, 0))
        self.assertIsNone(analysis.first_win(2, -1))

    def test_telemetry_uses_endpoint_energy_and_handles_unavailable_counters(self):
        samples = [{k: 10 for k in analysis.SENSORS} | {
            "time_ns": i * 10**9, "read_duration_ns": 10, "energy_mj": 7000 + i * 1200
        } for i in range(3)]
        self.assertEqual(analysis.telemetry({"telemetry": samples})["board_energy_j"], 2.4)
        self.assertEqual(analysis.telemetry({"telemetry": samples})["power_integral_j"], 20.0)
        samples[-1]["energy_mj"] = 0
        with self.assertRaises(ValueError):
            analysis.telemetry({"telemetry": samples})
        samples[-1]["energy_mj"] = None
        self.assertIsNone(analysis.telemetry({"telemetry": samples})["board_energy_j"])

    def test_rejects_mixed_or_broken_measurements(self):
        cases = [{"experiment_id": "33_transpose", "variant": key, "small_items": "8"}
                 for key in ["naive", "tiled"]]
        rows = [{"experiment_id": "33_transpose", "variant": key, "problem_size": 8, "iteration": i % 2,
                 "correctness_pass": True, "gpu_ms": 0.000002, "gbps": 32,
                 "notes": f"profile_run=2;profile_start_ns={i * 10};profile_end_ns={i * 10 + 7};"
                          "payload_bytes_per_element=8;prepare_ns=1;dispatch_wall_ns=4;validation_ns=2;full_wall_ns=7"}
                for i, key in enumerate(["tiled", "tiled", "naive", "naive"])]
        data = {"rows": rows, "metadata": {
            "gpu_device_uuid": "A", "nvml_uuid": "A", "gpu_timestamps_supported": True,
            "validation_enabled": False, "timed_iterations": 2, "warmup_iterations": 1,
            "measurement_revision": "algorithm-phase-profile-v1"},
            "telemetry": [{"time_ns": 0}, {"time_ns": 40}]}
        validate(data, cases, 2, "small")
        result = analysis.launch(rows[:2])
        self.assertAlmostEqual(result["dispatch_io_wall_ms"], 0.000004)
        self.assertIsNone(result["upload_wall_ms"])
        self.assertEqual(result["byte_basis"], "logical_payload")
        for field, value in [("variant", "naive"), ("iteration", 1), ("correctness_pass", False),
                             ("gpu_ms", float("nan")), ("notes", rows[0]["notes"].replace("wall_ns=7", "wall_ns=9"))]:
            bad = copy.deepcopy(data)
            bad["rows"][0][field] = value
            with self.assertRaises(ValueError):
                validate(bad, cases, 2, "small")
        data["metadata"]["nvml_uuid"] = "B"
        with self.assertRaises(ValueError):
            validate(data, cases, 2, "small")

    def test_paired_statistics_and_shared_packing_cost(self):
        # The median of ratios differs from the ratio of medians for this data.
        case = {"experiment_id": "55_example", "variant": "fused", "baseline": "split", "unit": "samples",
                "small_items": "10", "large_items": "20", "matched_rate_change_pct": "0"}
        observations = {}
        for run, size, _ in plan("55"):
            baseline, target = [(1, 1), (10, 5), (10, 1), (100, 10)][(run - 1) % 4]
            for key, duration in (("split", baseline), ("fused", target)):
                ms = duration * (2 if size == "large" else 1)
                observations["55_example", key, size, run] = {
                    **{phase + "_ms": None for phase in analysis.DURATIONS},
                    "gpu_ms": ms, "dispatch_io_wall_ms": ms, "full_wall_ms": ms, "layout_once_ms": 2,
                    "timings": 4, "gpu_share_pct": 100, "million_items_s": 1, "model_gbps": 1,
                    "items": case[size + "_items"], "byte_basis": "estimated_requests", "model_bytes": 4,
                    "upload_bytes": 4, "readback_bytes": 4}
        summary = analysis.summarize(case, "large", observations)
        self.assertEqual(summary["gpu_speedup"], 6)
        self.assertEqual(summary["gpu_wins"], 6)
        self.assertEqual(summary["extra_layout_ms"], 0)
        self.assertEqual(summary["gpu_first_win"], 1)
        self.assertEqual(summary["rate_change_pct"], 0)
        self.assertEqual(summary["timings"], 32)


if __name__ == "__main__":
    unittest.main()
