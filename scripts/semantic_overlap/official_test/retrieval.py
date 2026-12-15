"""Measure direct Recall@10% on every official test map for two frozen training experiments."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from datasets.shape_dataset import PARTIALSMALDataset
from networks.semantic_overlap_network import SemanticOverlapNet
from scripts.semantic_overlap.descriptor_eval.score import ROOT, norm, sha, write_csv
from scripts.semantic_overlap.dino_controls import historical
from scripts.semantic_overlap.official_test.evaluate import inputs, pair_inventory
from utils.collate_utils import custom_collate_fn
from utils.geometry_util import hash_arrays

OUTPUT = ROOT / "official-test-retrieval"
RECEIPT = ROOT / "official-test/evaluation.json"
TEST_HASH = "886ec7a43800dffa6094a9e791985fddc21ede3abebf8db4bccb0a0a0149b2e8"
SEEDS = (1234, 42, 2027)
EXPERIMENTS = {"historical-15200": 15200, "new-30000": 30000}
ARMS = ("E2", "E5")


def steps(end):
    return sorted({*range(2500, end + 1, 2500), 15200})


def checkpoint_inventory(weights):
    inventory = []
    for experiment, end in EXPERIMENTS.items():
        for arm in ARMS:
            for seed in SEEDS:
                folder = (historical(seed, arm) if end == 15200
                          else ROOT / "e2-e5-30000" / arm / str(seed))
                run = json.loads((folder / "run.json").read_bytes())
                hashes = json.loads((folder / "checkpoint-hashes.json").read_bytes())
                assert (run["arm"], run["seed"], run["updates"]) == (arm, seed, end)
                assert hashes == run["checkpoints"]
                assert set(hashes) == {f"step-{s}.pth" for s in steps(end)}
                for step in steps(end):
                    name = f"step-{step}.pth"
                    path = folder.relative_to(ROOT) / name
                    assert sha(weights / path) == hashes[name], path
                    inventory.append(dict(experiment=experiment, model=arm, seed=seed, step=step,
                                          checkpoint=str(path), sha256=hashes[name]))
    assert len({r["sha256"] for r in inventory}) == len(inventory) == 120
    return inventory


def load_test(test_root):
    assert sha(RECEIPT) == TEST_HASH
    receipt = json.loads(RECEIPT.read_bytes())
    for name, digest in receipt["feature_sha256"].items():
        assert sha(test_root / name) == digest, name
    archived = {(r["source"], r["target"]): r for r in receipt["maps"]}
    ds = PARTIALSMALDataset(str(test_root), return_corr=True, return_dist=False, return_dino=True,
                            return_faces=True, return_evecs=True, num_evecs=50)
    meshes, maps, caches = {}, {}, set()
    for a, b, index in pair_inventory(ds):
        batch = custom_collate_fn([ds[index]])
        shapes = {s["name"][0]: s for s in batch.values()}
        assert set(shapes) == {a, b}
        for source, target in ((a, b), (b, a)):
            record = archived[source, target]
            path = test_root / "maps" / f"{source}_{target}.vts"
            assert record["pair"] == [a, b] and sha(path) == record["map_sha256"]
            shape = shapes[source]
            if source not in meshes:
                assert sha(test_root / "shapes" / (source + ".off")) == record["off_sha256"]
                h = hash_arrays((shape["verts"][0].numpy(), shape["faces"][0].numpy()))
                caches.update(f"{directory}/{h}_0.npz" for directory in ("dino", "diffusion"))
                meshes[source] = inputs(shape, "cpu")
            raw = np.loadtxt(path, dtype=np.int64)
            assert raw.shape == (shape["verts"].shape[1],) and raw.min() >= -1
            assert raw.max() < shapes[target]["verts"].shape[1]
            np.testing.assert_array_equal(raw >= 0, shape["partiality_mask"].flatten().numpy())
            q = np.flatnonzero(raw >= 0)
            maps[source, target] = q, raw[q]
    assert set(maps) == set(archived) and caches == set(receipt["feature_sha256"])
    assert len(meshes) == 89 and len(maps) == 100 and sum(len(q) for q, _ in maps.values()) == 120931
    return meshes, maps


def hits_at_ten(source, target, queries, matches):
    # Counting candidates ahead of the true match is equivalent to validation's stable descending sort.
    target_ids = np.arange(len(target))
    k = (10 * len(target) + 99) // 100
    hits = 0
    for start in range(0, len(queries), 512):
        gt = matches[start:start + 512]
        scores = source[queries[start:start + 512]] @ target.T
        truth = scores[np.arange(len(gt)), gt, None]
        ahead = np.count_nonzero(scores > truth, axis=1)
        ahead += np.count_nonzero((scores == truth) & (target_ids < gt[:, None]), axis=1)
        hits += int(np.count_nonzero(ahead < k))
    return hits


def score(fields, maps, identity):
    rows = []
    for (source, target), (q, gt) in maps.items():
        n = len(fields[target])
        hits = hits_at_ten(fields[source], fields[target], q, gt)
        rows.append(dict(**identity, source=source, target=target, target_vertices=n,
                         k=(10 * n + 99) // 100, queries=len(q), hits=hits, recall_10=hits / len(q)))
    queries = sum(r["queries"] for r in rows)
    hits = sum(r["hits"] for r in rows)
    return rows, dict(**identity, queries=queries, hits=hits, recall_10=hits / queries)


def report(totals, baseline):
    summaries = []
    figures = []
    for experiment, end in EXPERIMENTS.items():
        fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
        grid = steps(end)
        ax.axhline(baseline, label="DINO", color="#595E66", linestyle="--")
        for step in grid:
            summaries.append(dict(experiment=experiment, model="DINO", step=step,
                                  recall_10_mean=baseline, recall_10_sample_sd=""))
        for arm, color, marker in (("E2", "#0072B2", "o"), ("E5", "#B44913", "s")):
            centers, bands = [], []
            for step in grid:
                sample = [r for r in totals if (r["experiment"], r["model"], r["step"]) == (experiment, arm, step)]
                assert len(sample) == 3 and {r["seed"] for r in sample} == set(SEEDS)
                values = [r["recall_10"] for r in sample]
                mid, sd = mean(values), stdev(values)
                centers.append(mid)
                bands.append(sd)
                summaries.append(dict(experiment=experiment, model=arm, step=step,
                                      recall_10_mean=mid, recall_10_sample_sd=sd))
            ax.fill_between(grid, np.subtract(centers, bands), np.add(centers, bands),
                            color=color, alpha=.17, linewidth=0)
            ax.plot(grid, centers, marker=marker, markersize=4, color=color, label=arm)
        label = "Historical" if end == 15200 else "New"
        ax.set(title=f"Official PartialSMAL test · {label} {end:,}-update runs",
               xlabel="Optimizer updates", ylabel="Recall@10% of target vertices")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, ncol=3)
        figures.append((experiment, fig, ax))
    bounds = [ax.get_ylim() for _, _, ax in figures]
    for experiment, fig, ax in figures:
        ax.set_ylim(min(lo for lo, _ in bounds), max(hi for _, hi in bounds))
        fig.savefig(OUTPUT / f"{experiment}.png", dpi=180)
        plt.close(fig)
    write_csv(OUTPUT / "mean-sd.csv", summaries)


@torch.inference_mode()
def main(test_root, weights):
    inventory = checkpoint_inventory(weights)
    with patch("utils.geometry_util.compute_operators", side_effect=RuntimeError("operator cache miss")), \
         patch("utils.dino_util.compute_shape_dino_features", side_effect=RuntimeError("DINO cache miss")):
        meshes, maps = load_test(test_root)
    identity = dict(experiment="shared", model="DINO", seed="", step="")
    rows, fixed = score({n: norm(s["dino"][0].numpy()) for n, s in meshes.items()}, maps, identity)
    totals = [dict(**fixed, checkpoint="", sha256="")]
    for item in inventory:
        path = weights / item["checkpoint"]
        assert sha(path) == item["sha256"], path
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert state["iter"] == item["step"]
        net = SemanticOverlapNet().eval()
        net.load_state_dict(state["networks"]["semantic_overlap_net"], strict=True)
        fields = {n: norm(net.feature_extractor(data=s)[0].numpy()) for n, s in meshes.items()}
        identity = {k: item[k] for k in ("experiment", "model", "seed", "step")}
        measured, total = score(fields, maps, identity)
        rows.extend(measured)
        totals.append(dict(**total, checkpoint=item["checkpoint"], sha256=item["sha256"]))
        del fields
        if item["step"] == EXPERIMENTS[item["experiment"]]:
            print(item["experiment"], item["model"], item["seed"], "complete", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    write_csv(OUTPUT / "per-direction.csv", rows)
    write_csv(OUTPUT / "per-seed.csv", totals)
    report(totals, fixed["recall_10"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, default=Path("results/semantic_overlap/official-test/test"))
    parser.add_argument("--weights", type=Path, default=Path("results/semantic_overlap"))
    args = parser.parse_args()
    main(args.test_root, args.weights)
