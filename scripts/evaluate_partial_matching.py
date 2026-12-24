"""Controlled PartialSMAL partial-map oracles. Run from the repository root."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from scripts.evaluate_oracle_pck import build_oracle_evaluation
from utils.fmap_util import nn_query, _fmap2pointmap
from utils.tensor_util import to_device, to_numpy


OUTPUT = Path("research-results/dino-wacc0-partial-matching")
REFERENCE = Path("research-results/dino-wacc0-oracle-pck/geodesic_errors.npz")


def extraction_maps(target, query, valid_x, mask_y):
    """Use original indices on both meshes, rejecting only after the NN search."""
    all_x = nn_query(target, query).flatten()
    in_x = valid_x[nn_query(target.index_select(-2, valid_x), query)].flatten()
    return dict(A=all_x, B=all_x.masked_fill(~mask_y, -1), C=in_x, D=in_x.masked_fill(~mask_y, -1))


def predict(net, x, y):
    mask_x, mask_y = [s["partiality_mask"][0].bool() for s in (x, y)]
    valid_x = torch.where(mask_x)[0]
    if not valid_x.numel() or not mask_y.any():
        raise ValueError(f"Empty overlap: {y['name']} -> {x['name']}")
    fx, fy = (net.feature_extractor(data=s) for s in (x, y))
    direct = extraction_maps(normalize(fx, dim=-1), normalize(fy, dim=-1), valid_x, mask_y)
    maps = {"direct_" + v: p for v, p in direct.items()}

    # The original solver receives raw learned descriptors and the original mass-weighted
    # projections. Only the descriptor rows supplied to those projections vary.
    masked_x = fx * mask_x[:, None]
    masked_y = fy * mask_y[:, None]
    for variant, features_x, features_y in [
        ("D", fx, fy),
        ("E1", masked_x, fy),
        ("E2", fx, masked_y),
        ("E3", masked_x, masked_y),
    ]:
        cxy = net.fmreg_net(
            features_x,
            features_y,
            x["evals"][0],
            y["evals"][0],
            x["evecs_trans"][0],
            y["evecs_trans"][0],
        ).squeeze(0)
        target, query = _fmap2pointmap(cxy, x["evecs"][0], y["evecs"][0])
        if variant == "D":
            baseline = extraction_maps(target, query, valid_x, mask_y)
            maps.update({"fmap_" + v: p for v, p in baseline.items()})
        else:
            p = valid_x[nn_query(target[valid_x], query)]
            maps["fmap_" + variant] = p.masked_fill(~mask_y, -1)
    return maps


@torch.no_grad()
def evaluate():
    model, loader = build_oracle_evaluation()
    maps, errors = defaultdict(list), defaultdict(list)
    directions, map_offsets, gt_offsets = [], [0], [0]
    for data in loader:
        x, y = data["first"], data["second"]
        cx, cy = to_numpy(x["corr"]), to_numpy(y["corr"])
        mask_x, mask_y = [to_numpy(s["partiality_mask"]).astype(bool) for s in (x, y)]
        np.testing.assert_array_equal(np.flatnonzero(mask_y), cy)
        dist = to_numpy(x["dist"])
        variants = predict(
            model.networks["echo_match_net"], to_device(x, model.device), to_device(y, model.device)
        )
        directions.append((y["name"][0], x["name"][0]))
        gt_offsets.append(gt_offsets[-1] + len(cy))
        map_offsets.append(map_offsets[-1] + len(mask_y))
        errors["source_vertex"].append(cy)
        errors["gt_target_vertex"].append(cx)
        errors["gt_target_in_mask"].append(mask_x[cx])
        for key, tensor in variants.items():
            variant = key.split("_")[1]
            p = to_numpy(tensor)
            np.testing.assert_equal(p.shape, mask_y.shape)
            if np.any((p < -1) | (p >= len(mask_x))) or np.any(p[cy] < 0):
                raise ValueError(f"Invalid point map {key} for {directions[-1]}")
            accepted = p >= 0
            np.testing.assert_array_equal(
                accepted, np.ones_like(mask_y) if variant in ("A", "C") else mask_y
            )
            if variant not in ("A", "B") and not mask_x[p[accepted]].all():
                raise ValueError(f"{key} selected a target outside the GT overlap")
            errors[key].append(model.metrics["geo_error"](dist, cx, cy, p, return_mean=False))
            maps[key].append(p.astype(np.int32))

    shared = dict(directions=np.asarray(directions))
    predictions = dict(
        shared, offsets=map_offsets, **{k: np.concatenate(v) for k, v in maps.items()}
    )
    observations = dict(
        shared, offsets=gt_offsets, **{k: np.concatenate(v) for k, v in errors.items()}
    )
    with np.load(REFERENCE) as ref:
        for key in (
            "directions",
            "offsets",
            "source_vertex",
            "gt_target_vertex",
            "gt_target_in_mask",
        ):
            np.testing.assert_array_equal(observations[key], ref[key])
        for key, old in [("direct_A", "point"), ("direct_C", "point_oracle_restricted")]:
            np.testing.assert_array_equal(observations[key], ref[old])
    assert len(set(directions)) == len(directions) == 100 and gt_offsets[-1] == 120931
    assert np.count_nonzero(~observations["gt_target_in_mask"]) == 161
    OUTPUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUTPUT / "maps.npz", **predictions)
    np.savez_compressed(OUTPUT / "errors.npz", **observations)


if __name__ == "__main__":
    evaluate()
