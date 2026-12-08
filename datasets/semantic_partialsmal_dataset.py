"""PartialSMAL with optional per-mesh language annotations, training only."""
from pathlib import Path
import numpy as np
import torch

from datasets.shape_dataset import PARTIALSMALDataset
from utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class SemanticPartialSMALDataset(PARTIALSMALDataset):
    def __init__(self, data_root, annotations_root=None, **config):
        super().__init__(data_root, **config)
        self.annotations_root = Path(annotations_root) if annotations_root else None
        if self.annotations_root is not None:
            # Fail before training if any required annotation is missing.
            names = set()
            for filename in self.partial_corr_files:
                parts = Path(filename).stem.split("_")
                names.update(("_".join(parts[:4]), "_".join(parts[4:8])))
            missing = sorted(name for name in names
                             if not (self.annotations_root / (name + ".npz")).is_file())
            if missing:
                raise FileNotFoundError(f"{len(missing)} missing annotations in "
                                        f"{self.annotations_root}: {missing[:8]}")

    def __getitem__(self, index):
        pair = super().__getitem__(index)
        if self.annotations_root is None:
            return pair
        for key in ("first", "second"):
            shape = pair[key]
            path = self.annotations_root / (shape["name"] + ".npz")
            with np.load(path, allow_pickle=False) as data:
                ids = data["region_ids"]
                embeddings = data["text_embeddings"]
                if ids.dtype != np.int64 or ids.shape != (len(shape["verts"]),):
                    raise ValueError(f"{path}: invalid region_ids or vertex count")
                if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
                    raise ValueError(f"{path}: invalid text_embeddings")
                if np.any(ids < -1) or np.any(ids >= len(embeddings)) or not np.any(ids >= 0):
                    raise ValueError(f"{path}: invalid or entirely missing region IDs")
                shape["region_ids"] = torch.from_numpy(ids.copy())
                shape["text_embeddings"] = torch.from_numpy(embeddings.astype(np.float32))
        return pair
