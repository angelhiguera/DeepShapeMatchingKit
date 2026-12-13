"""One disposable optimizer step using the E1 config and a disjoint-category pair."""
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import yaml

from datasets import build_dataset
from models import build_model
from scripts.semantic_overlap.anatomy import CATEGORIES
from utils.collate_utils import custom_collate_fn
from utils.misc import set_random_seed
from utils.tensor_util import to_device


def run():
    config = Path("options/semantic_overlap/train/anatomical_e1.yaml")
    opt = yaml.safe_load(config.read_text())
    opt.update(is_train=True, dist=False)
    set_random_seed(opt["manual_seed"])
    options = opt["datasets"]["train_dataset"]
    subset_path = Path(options["subset_manifest"])
    manifest = json.loads(subset_path.read_text())
    dataset = build_dataset(options)
    assert len(dataset) == len(manifest["pairs"]) == 5
    # In frozen order, take the first disjoint-category pair informative in both directions.
    def suitable(p):
        a, b = [manifest["meshes"][n]["categories"] for n in p["meshes"]]
        return not (a.keys() & b.keys()) and all(d["counts"]["informative"] for d in p["directions"])
    index = next(i for i, p in enumerate(manifest["pairs"]) if suitable(p))
    pair = manifest["pairs"][index]
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        data = custom_collate_fn([dataset[index]])
    report = dict(job=os.environ["SLURM_JOB_ID"], gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  seed=opt["manual_seed"], map=pair["sample_map"], dataset_samples=len(dataset), shapes={})
    for shape in data.values():
        name = shape["name"][0]
        ids = shape["anatomical_ids"][0].numpy()
        with np.load(subset_path.parent / (name + ".npz")) as f:
            regions = f["vertex_partfield_ids"]
            np.testing.assert_array_equal(ids, f["anatomical_ids"])
        groups = {c: int((ids == i).sum()) for i, c in enumerate(CATEGORIES) if i in ids}
        assert groups == manifest["meshes"][name]["categories"]
        report["shapes"][name] = dict(vertices=len(ids), eligible=int((ids >= 0).sum()), groups=groups,
                                      contributing_regions={c: np.unique(regions[ids == CATEGORIES.index(c)]).tolist()
                                                            for c in groups})
        assert shape["partiality_mask"].numel() == len(ids)
    assert any(len(regions) > 1 for shape in report["shapes"].values()
               for regions in shape["contributing_regions"].values())

    model = build_model(opt)
    net = model.networks["semantic_overlap_net"]
    extractor_param = next(net.feature_extractor.parameters())
    initial = extractor_param.detach().clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model.feed_data(data)
    model.optimize_parameters()
    torch.cuda.synchronize()
    report["step_seconds"] = time.monotonic() - start
    report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    report.update({k: float(v) for k, v in model.get_loss_metrics().items()})
    report["rnc_loss"] = report["rnc_loss_weighted"] / model.rnc_weight
    assert report["rnc_extractor_grad_norm"] > 0 and report["bce_extractor_grad_norm"] > 0
    assert not torch.equal(initial, extractor_param)
    assert all(p.grad.isfinite().all() for p in net.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad():
        x, y = [to_device(data[k], model.device) for k in ("first", "second")]
        original = net(x, y)
        # The network reads DINO shape descriptors and spectral operators only.
        clean = [{k: v for k, v in s.items() if k not in ("anatomical_ids", "corr", "partiality_mask")}
                 for s in (x, y)]
        for actual, expected in zip(net(*clean), original):
            torch.testing.assert_close(actual, expected)
    report["inference_without_annotations_or_targets"] = True
    with Path("../smoke.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
