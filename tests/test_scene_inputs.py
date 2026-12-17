"""Check that optional region constraints use only caller-provided scene data."""

import tempfile
import unittest
from pathlib import Path

from train import _selected_crop_ids, resolve_d14_crop_spec_path


class SceneInputTests(unittest.TestCase):
    def test_unset_regions_do_not_select_every_region(self):
        for empty in ("", " ", " , "):
            with self.assertRaises(ValueError):
                _selected_crop_ids(empty)

    def test_explicit_selection(self):
        self.assertEqual(_selected_crop_ids("a, b, a"), {"a", "b"})

    def test_no_fallback_to_a_private_scene(self):
        with self.assertRaises(ValueError):
            resolve_d14_crop_spec_path(".", "")

    def test_scene_relative_and_absolute_files(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "example.json"
            self.assertEqual(resolve_d14_crop_spec_path(root, file.name), file)
            self.assertEqual(resolve_d14_crop_spec_path(root, file), file)
