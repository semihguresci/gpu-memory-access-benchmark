from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def load_analyzer(number: int):
    path = next((ROOT / "experiments").glob(f"{number}_*/scripts/analyze_*.py"))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measurement(variant: str, notes: str, iteration: int = 0) -> dict:
    return dict(variant=variant, notes=notes, iteration=iteration, problem_size=1024, gpu_ms=1.0,
                end_to_end_ms=2.0, correctness_pass=True, throughput=1024000.0, gbps=0.008192)


class PairedStrategyTests(unittest.TestCase):
    def test_strategy_pairs_require_identical_ordered_inputs_and_work(self):
        for number, variants, work in (
            (38, ("frustum_direct_wide_scene", "clustered_culling_wide_scene"),
             "expected_visible_count=510;visible_ids_digest=1234"),
            (40, ("static_partitioned_skewed_tail", "persistent_queue_skewed_tail"), "total_task_iterations=1234"),
        ):
            with self.subTest(experiment=number):
                analyzer = load_analyzer(number)
                digest = "18446744073709551614"
                notes = f"input_digest={digest};{work}"
                rows = [measurement(variant, notes, iteration) for variant in variants for iteration in range(2)]
                relative = analyzer._build_relative(analyzer._build_summary(pd.DataFrame(rows)))
                self.assertEqual(relative["input_digest"].tolist(), [digest, digest])
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    analyzer._build_summary(pd.DataFrame(rows[:-1]))
                for bad_notes in (work, notes.replace(digest, str(int(digest) + 1)), notes.replace("1234", "1235")):
                    with self.assertRaises(ValueError):
                        analyzer._build_summary(pd.DataFrame(rows[:-1] + [dict(rows[-1], notes=bad_notes)]))

    def test_light_distribution_changes_keep_atomic_and_candidate_work_matched(self):
        analyzer = load_analyzer(39)
        rows = [
            measurement(f"{mode}_{scene}",
                        f"expected_total_overlaps=8192;observed_total_overlaps=8192;candidate_tile_tests={tests}")
            for mode, tests in (("light_atomic", 16384), ("tile_serial", 262144), ("tile_parallel_shared", 262144))
            for scene in ("uniform_lights", "center_clustered")
        ]
        self.assertEqual(len(analyzer._build_summary(pd.DataFrame(rows))), 6)
        for before in ("8192", "16384"):
            altered = dict(rows[0], notes=rows[0]["notes"].replace(before, "9999"))
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                analyzer._build_summary(pd.DataFrame([altered] + rows[1:]))

    def test_pipeline_request_rates_include_visibility_dependent_work(self):
        analyzer = load_analyzer(44)
        rows = [
            dict(measurement(variant, f"logical_payload_bytes=8192;visible_count=512;estimated_global_total_bytes={size}"),
                 dispatch_count=dispatches)
            for variant, dispatches, size in (("staged_three_dispatch", 3, 34816), ("fused_single_dispatch", 1, 16384))
        ]
        summary = analyzer._build_summary(pd.DataFrame(rows))
        relative = analyzer._build_relative(summary).set_index("variant")
        self.assertEqual(relative["useful_payload_gbps_median"].nunique(), 1)
        self.assertAlmostEqual(relative.loc["fused_single_dispatch", "estimated_request_gbps_ratio_vs_staged"],
                               16384 / 34816)
        rows[0]["notes"] = rows[0]["notes"].replace("34816", "8192")
        with self.assertRaisesRegex(ValueError, "traffic"):
            analyzer._build_summary(pd.DataFrame(rows))

    def test_initial_requests_count_towards_time_per_load_but_are_independent(self):
        analyzer = load_analyzer(46)
        rows = [
            dict(measurement(f"chain_{count}",
                             f"chain_count={count};chain_steps={64 // count};walk_total_loads=64;"
                             f"initial_loads_per_invocation={count};dependent_loads_per_invocation={64 - count};"
                             "chain_start_mapping=bijective_lane_block_permutation;result_checksum=1234"),
                 experiment_id=analyzer.EXPERIMENT_ID)
            for count in (1, 2, 4, 8, 16)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.json"
            path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
            frame, _ = analyzer._load_frame(path)
            table = analyzer._build_latency(analyzer._build_summary(frame)).set_index("variant")
            self.assertEqual(table.loc["chain_16", "dependent_loads_per_invocation"], 48)
            self.assertEqual(table.loc["chain_1", "dependent_loads_per_invocation"], 63)
            self.assertTrue((table["ns_per_requested_load_median"] == 1e6 / (1024 * 64)).all())
            rows[-1]["notes"] = rows[-1]["notes"].replace("=48;", "=64;")
            path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "load counts"):
                analyzer._load_frame(path)
