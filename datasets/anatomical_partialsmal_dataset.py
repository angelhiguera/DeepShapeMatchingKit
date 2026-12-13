"""One training sample per frozen pair. The parent loads both directional masks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from datasets.shape_dataset import PARTIALSMALDataset
from scripts.semantic_overlap.anatomy import CATEGORIES
from utils.registry import DATASET_REGISTRY


def check_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Frozen subset hash mismatch: {path}")


@DATASET_REGISTRY.register()
class AnatomicalPartialSMALDataset(PARTIALSMALDataset):
    def __init__(self, data_root, subset_manifest, load_anatomy=False, **config):
        super().__init__(data_root, **config)
        manifest_path = Path(subset_manifest)
        subset = json.loads(manifest_path.read_text())
        if subset["categories"] != list(CATEGORIES) or not self.return_corr:
            raise ValueError("Expected anatomical category order and directional overlap maps")
        root = Path(data_root)
        self.anatomical_ids = {}
        maps = []
        seen = set()
        for pair in subset["pairs"]:
            a, b = pair["meshes"]
            names = {f"{a}_{b}.vts", f"{b}_{a}.vts"}
            if (a == b or a > b or (a, b) in seen or pair["sample_map"] not in names
                    or {d["map"] for d in pair["directions"]} != names):
                raise ValueError(f"Invalid anatomical subset pair {a}, {b}")
            seen.add((a, b))
            for d in pair["directions"]:
                check_file(root / "maps" / d["map"], d["sha256"])
            maps.append(str(root / "maps" / pair["sample_map"]))
        for name in sorted({name for pair in seen for name in pair}):
            info = subset["meshes"][name]
            check_file(root / "shapes" / (name + ".off"), info["off_sha256"])
            if load_anatomy:
                archive = manifest_path.parent / (name + ".npz")
                check_file(archive, info["archive_sha256"])
                with np.load(archive, allow_pickle=False) as data:
                    ids = data["anatomical_ids"]
                if (ids.dtype != np.int64 or ids.shape != (info["vertices"],)
                        or np.any((ids < -1) | (ids >= len(CATEGORIES)))):
                    raise ValueError(f"Invalid anatomical IDs for {name}")
                self.anatomical_ids[name] = torch.from_numpy(ids)
        self.partial_corr_files = maps
        self._size = len(maps)

    def __getitem__(self, index):
        pair = super().__getitem__(index)
        if self.anatomical_ids:
            for shape in pair.values():
                shape["anatomical_ids"] = self.anatomical_ids[shape["name"]]
        return pair
