"""Small CPU regressions for camera selection and OFF/PartField label transfer."""
import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/semantic_overlap"))
from export_annotation import validated_labels, verify_order, vertex_regions
from render_multiview import select_views


class PreprocessingTest(unittest.TestCase):
    def test_complementary_views(self):
        counts = np.array([[90, 90, 2], [1, 1, 50], [1, 1, 1], [0, 0, 0]])
        selected, usable = select_views(counts, 3, 5, 0.05)
        self.assertEqual(selected, [0, 2])
        self.assertFalse(usable[2:].any())
        selected, usable = select_views(counts, 3, 100, 0.05)
        self.assertEqual(selected, [0])
        self.assertFalse(usable.any())

    def test_index_and_area_transfer(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -3, 0], [2, 2, 2]])
        faces = [[0, 1, 2], [1, 0, 3]]
        def mesh(v, f):
            return trimesh.Trimesh(vertices=v, faces=f, process=False)
        original = mesh(vertices, faces)
        verify_order(original, mesh(vertices * 4 + 30, faces))
        with self.assertRaises(ValueError):
            verify_order(original, mesh(vertices, faces[::-1]))
        with self.assertRaises(ValueError):
            verify_order(original, mesh(vertices[::-1], faces))
        raw = np.array([4, 17])
        part_ids, ids = vertex_regions(original, raw)
        np.testing.assert_array_equal(part_ids, [4, 17])
        np.testing.assert_array_equal(ids, [1, 1, 0, 1, -1])
        np.testing.assert_array_equal(raw, [4, 17])

    def test_annotation_mapping(self):
        regions = [4, 17, 26]
        manifest = {"selection": {"regions": [
            {"partfield_id": rid, "images": [{"view": 2, "qualified": True}]}
            for rid in regions]}}
        rows = [{"partfield_id": rid, "status": "named", "label": "leg", "views": [2]}
                for rid in reversed(regions)]
        rows[0].update(status="ambiguous", label=None)
        self.assertEqual(validated_labels({"regions": rows}, manifest, regions), ["leg", "leg", None])
        rows[1]["views"] = [5]
        with self.assertRaises(ValueError):
            validated_labels({"regions": rows}, manifest, regions)


if __name__ == "__main__":
    unittest.main()
