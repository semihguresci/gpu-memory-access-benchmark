from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import run_experiment_data_collection as collection
from run_experiment_data_collection import SIZE_PRESETS, build_run_label, resolve_scratch_size


class ScratchSizeResolutionTests(unittest.TestCase):
    def test_omitted_size_and_preset_uses_experiment_default(self) -> None:
        self.assertIsNone(resolve_scratch_size(None, None))

    def test_explicit_size_is_forwarded_unchanged(self) -> None:
        self.assertEqual(resolve_scratch_size("4M", None), "4M")
        self.assertEqual(resolve_scratch_size("256M", None), "256M")

    def test_preset_expands_to_mapped_size(self) -> None:
        for preset, expected in SIZE_PRESETS.items():
            with self.subTest(preset=preset):
                self.assertEqual(resolve_scratch_size(None, preset), expected)

    def test_size_and_preset_cannot_be_combined(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            resolve_scratch_size("4M", "small")

    def test_unknown_preset_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown --size-preset"):
            resolve_scratch_size(None, "huge")


class ProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        root_patch = patch.object(collection, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.binary = self.root / "benchmark"
        for path in (self.binary, self.root / "CMakeLists.txt", self.root / "CMakePresets.json"):
            path.touch()

    def test_git_status_covers_untracked_and_staged_only_changes(self) -> None:
        def git(*args: str) -> None:
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

        git("init")
        git("add", ".")
        git("-c", "user.name=Tests", "-c", "user.email=tests@example.invalid", "commit", "-m", "baseline")
        self.assertFalse(collection._source_provenance(self.binary)["working_tree_dirty"])
        (self.root / "src").mkdir()
        (self.root / "src" / "new.cpp").touch()
        self.assertTrue(collection._source_provenance(self.binary)["working_tree_dirty"])
        git("add", "src")
        self.assertTrue(collection._source_provenance(self.binary)["working_tree_dirty"])

    def test_only_complete_build_directory_bundles_are_accepted(self) -> None:
        sources = self.root / "shaders" / "nested"
        sources.mkdir(parents=True)
        (sources / "a.comp").touch()
        (sources / "b.comp").touch()
        bundle = self.root / "bundle"
        bundle.mkdir()
        (bundle / "a.comp.spv").write_bytes(b"first")
        output = self.root / "results.json"
        metadata = {"shader_binary_directory": str(bundle)}
        output.write_text(json.dumps({"metadata": metadata}))
        with self.assertRaisesRegex(ValueError, "Rebuild"):
            collection._attach_provenance(output, {})
        metadata["shader_resolution"] = "build_directory_only"
        output.write_text(json.dumps({"metadata": metadata}))
        with self.assertRaisesRegex(ValueError, "b.comp.spv"):
            collection._attach_provenance(output, {})
        (bundle / "b.comp.spv").write_bytes(b"second")
        collection._attach_provenance(output, {})
        record = json.loads(output.read_text())["metadata"]["provenance"]
        self.assertEqual(record["shader_bundle_file_count"], 2)
        self.assertEqual(record["shader_bundle_sha256"], collection._hash_files(list(bundle.iterdir()), bundle))

    def test_invalid_export_does_not_replace_previous_collection(self) -> None:
        output = self.root / "results.json"
        output.write_text("previous")

        def stale_binary(args: list[str]) -> None:
            Path(args[-1]).write_text("{}")

        with patch.dict(collection.EXPERIMENT_CONFIG, {"test": SimpleNamespace(output_path=output)}), \
                patch.object(collection, "_run_command", stale_binary), self.assertRaisesRegex(ValueError, "Rebuild"):
            collection._run_one_collection(self.binary, {}, "test", [], "4M", False, "")
        self.assertEqual(output.read_text(), "previous")


class RunLabelTests(unittest.TestCase):
    def test_single_run_keeps_label_unchanged(self) -> None:
        self.assertEqual(build_run_label("", 1, 1), "")
        self.assertEqual(build_run_label("integrity_fixes", 1, 1), "integrity_fixes")

    def test_multiple_runs_append_index(self) -> None:
        self.assertEqual(build_run_label("", 1, 3), "run1")
        self.assertEqual(build_run_label("", 3, 3), "run3")
        self.assertEqual(build_run_label("repeat", 2, 3), "repeat_run2")


if __name__ == "__main__":
    unittest.main()
