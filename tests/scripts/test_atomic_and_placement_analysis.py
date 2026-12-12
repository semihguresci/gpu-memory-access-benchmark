import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


def load_analyzer(number):
    root = Path(__file__).resolve().parents[2] / "experiments"
    path = next(root.glob(f"{number}_*/scripts/analyze_*.py"))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    return analyzer


def read_rows(analyzer, cases):
    rows = [
        {
            "experiment_id": analyzer.EXPERIMENT_ID, "variant": variant,
            "problem_size": 1024, "dispatch_count": dispatches, "iteration": 0,
            "correctness_pass": True, "gpu_ms": ms, "end_to_end_ms": ms + 0.1,
            "throughput": 1024 * dispatches * 1000 / ms, "gbps": 0.008192 * dispatches / ms,
            "notes": notes,
        }
        for variant, dispatches, ms, notes in cases
    ]
    with patch.object(Path, "read_text", return_value=json.dumps({"rows": rows})):
        return analyzer._load_frame(Path("synthetic.json"))[0]


class AnalysisTests(unittest.TestCase):
    def test_atomic_models_are_reported_and_cannot_be_mixed(self):
        for number, variants in (
            (23, ("global_atomics_uniform", "privatized_shared_uniform")),
            (25, ("global_append_uniform_dense", "coherent_append_uniform_dense")),
        ):
            with self.subTest(experiment=number):
                analyzer = load_analyzer(number)
                notes = "sample_count=1024;entity_count=1024;global_atomic_count=1024;atomic_rmw_model_bytes="
                cases = [(variant, 1, 1.0, notes + "8") for variant in variants]
                summary = analyzer._build_summary(read_rows(analyzer, cases))
                self.assertEqual(list(summary["global_atomic_count"]), [1024, 1024])
                relative = analyzer._build_relative(summary)
                self.assertEqual(list(relative["atomic_rmw_model_bytes"]), ["8"])
                cases[0] = variants[0], 1, 1.0, notes + "4"
                with self.assertRaisesRegex(ValueError, "atomic_rmw_model_bytes"):
                    read_rows(analyzer, cases)

    def test_signed_bandwidth_change_has_same_direction_as_ratio(self):
        analyzer = load_analyzer(26)
        summary = pd.DataFrame([
            dict(variant=f"offset_{offset}b", alignment_offset_bytes=offset, alignment_baseline=offset == 0,
                 problem_size=1024, gpu_ms_median=100 / rate, gbps_median=rate, throughput_median=rate * 100)
            for offset, rate in ((0, 100.0), (4, 90.0), (8, 120.0))
        ])
        relative = analyzer._build_relative(summary)
        self.assertEqual(relative["gbps_delta_pct_vs_aligned"].round(3).tolist(), [0.0, -10.0, 20.0])

    def test_reuse_includes_single_kernel_and_carries_live_and_active_counts(self):
        analyzer = load_analyzer(28)
        cases = []
        for count, direct_ms, staged_ms in ((1, 2.0, 3.0), (2, 4.0, 3.0)):
            for placement, ms, active in (("host_visible_direct", direct_ms, 2), ("device_local_staged", staged_ms, 4)):
                notes = (f"placement={placement};reuse_kernel_count={count};live_buffer_count=6;"
                         f"active_buffer_count={active};physical_residency_measured=false")
                cases.append((f"{placement}_{count}", count, ms, notes))
        summary = analyzer._build_summary(read_rows(analyzer, cases))
        self.assertEqual(set(summary["live_buffer_count"]), {6})
        self.assertEqual(set(summary["active_buffer_count"]), {2, 4})
        self.assertNotIn("resident_buffer_count", summary)
        reuse = analyzer._build_reuse_amortization(summary)
        self.assertEqual(reuse["chain_kernel_count"].tolist(), [1, 2])
        self.assertEqual(reuse["staged_over_direct_per_kernel_ratio"].tolist(), [1.5, 0.75])
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            analyzer._build_reuse_amortization(summary.iloc[1:])

    def test_occupancy_uses_low_shared_memory_from_the_same_placement(self):
        analyzer = load_analyzer(35)
        cases = []
        for suffix, placement, baseline, heap in (
            ("", "host_visible_direct", 12.0, 1), ("_staged", "device_local_staged", 1.0, 0)
        ):
            notes = f"placement={placement};input_heap_index={heap};output_heap_index={heap}"
            cases.extend([(f"low_smem{suffix}", 1, baseline, notes),
                          (f"high_smem{suffix}", 1, 2 * baseline, notes)])
        summary = analyzer._build_summary(read_rows(analyzer, cases))
        self.assertEqual(set(summary["input_heap_index"]), {0, 1})
        relative = analyzer._build_relative(summary)
        high = relative[relative["variant"].str.startswith("high_smem")]
        self.assertEqual(high["slowdown_vs_low_smem"].tolist(), [2.0, 2.0])
        with self.assertRaisesRegex(ValueError, "baseline"):
            analyzer._build_relative(summary[summary["variant"] != "low_smem_staged"])


if __name__ == "__main__":
    unittest.main()
