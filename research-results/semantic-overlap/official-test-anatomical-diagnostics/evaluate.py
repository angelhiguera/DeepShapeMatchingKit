"""Reproduce the six frozen diagnostic populations and score the endpoint on each split."""

import argparse
from collections import defaultdict
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from datasets.anatomical_partialsmal_dataset import (
    AnatomicalPartialSMALDataset,
    check_file,
)
from networks.semantic_overlap_network import SemanticOverlapNet
from scripts.semantic_overlap.anatomy import CATEGORIES, DISTANCES
from scripts.semantic_overlap.descriptor_eval import within_region as wr
from scripts.semantic_overlap.descriptor_eval import fixed_budget_retrieval as fb
from scripts.semantic_overlap.descriptor_eval.score import (
    ROOT,
    WORK,
    MANIFEST,
    norm,
    write_csv,
)
from scripts.semantic_overlap.dino_controls import historical
from scripts.semantic_overlap.official_test.evaluate import inputs
from scripts.semantic_overlap.official_test.retrieval import TEST_HASH, RECEIPT
from utils.collate_utils import custom_collate_fn

OUT = Path(__file__).resolve().parent
SIM = runpy.run_path(str(ROOT / "anatomical-similarity/analyze.py"))
TEST = ROOT / "official-test-anatomical"
STEP = 15200
SEEDS = wr.SEEDS
WEIGHTS = Path("results/semantic_overlap")
SPLITS = {
    "validation": (
        MANIFEST,
        WORK / "train",
        "9df7e33ab996a7c2c8128c50511d3188e5d4aed09c3bc9e9fb2291ad31c51d3c",
    ),
    "test": (
        TEST / "vertices/official_test.json",
        WEIGHTS / "official-test/test",
        "15c2928c254f7a3fee21f8e5df0276a57478c6bb0de743d3d1fc8371cfb5a163",
    ),
}


def models():
    nets = {}
    receipts = []
    for arm in ("E2", "E5"):
        for seed in SEEDS:
            folder = historical(seed, arm)
            run = wr.read(folder / "run.json")
            assert (run["arm"], run["seed"], run["updates"]) == (arm, seed, STEP)
            file = f"step-{STEP}.pth"
            h = wr.read(folder / "checkpoint-hashes.json")[file]
            assert h == run["checkpoints"][file]
            path = WEIGHTS / folder.relative_to(ROOT) / file
            check_file(path, h)
            state = torch.load(path, map_location="cpu", weights_only=True)
            assert state["iter"] == STEP
            net = SemanticOverlapNet().eval()
            net.load_state_dict(state["networks"]["semantic_overlap_net"], strict=True)
            nets[arm, seed] = net
            receipts.append(
                dict(model=arm, seed=seed, updates=STEP, path=str(path), sha256=h)
            )
    write_csv(OUT / "checkpoints.csv", receipts)
    return nets


def dataset(split):
    path, root, h = SPLITS[split]
    check_file(path, h)
    manifest = wr.read(path)
    assert manifest["categories"] == list(CATEGORIES) and manifest["distances"] == [
        list(r) for r in DISTANCES
    ]
    if split == "test":
        check_file(RECEIPT, TEST_HASH)
        for file, h in wr.read(RECEIPT)["feature_sha256"].items():
            check_file(root / file, h)
        for n, r in manifest["meshes"].items():
            check_file(TEST / "annotations" / (n + ".json"), r["annotation_sha256"])
    else:
        for line in (
            (ROOT / "e6-lambda005/validation-cache.sha256").read_text().splitlines()
        ):
            h, file = line.split()
            if file.startswith(("train/dino/", "train/diffusion/")):
                check_file(WORK / file, h)
        records = wr.read(MANIFEST.parents[1] / "coverage.json")["meshes"]
        for n, r in manifest["meshes"].items():
            check_file(Path(records[n]["annotation"]), r["annotation_sha256"])
    ds = AnatomicalPartialSMALDataset(
        str(root),
        path,
        load_anatomy=True,
        return_corr=True,
        return_dist=False,
        return_dino=True,
        return_faces=True,
        return_evecs=True,
        num_evecs=50,
    )
    return ds, manifest, root


def budget(dino, a, b, ids, q, gt, preds):
    base, guided = fb.tier_orders(ids)
    k = (len(ids) + 9) // 10
    result = defaultdict(list)
    for start in range(0, len(q), 256):
        order = np.argsort(
            -(dino[a][q[start : start + 256]] @ dino[b].T), axis=1, kind="stable"
        )
        for i, ranking in enumerate(order, start):
            tiers = {"A": None, "B": base}
            for seed in SEEDS:
                for method in "CD":
                    tiers[f"{method}_{seed}"] = guided[method, preds[seed][i]]
            for key, tier in tiers.items():
                hit = gt[i] in fb.candidates(ranking, tier, k)
                if (ids >= 0).sum() <= k and key != "A":
                    assert hit
                result[key].append(hit)
    return {k: np.asarray(v, dtype=bool) for k, v in result.items()}


@torch.inference_mode()
def evaluate(split, nets):
    ds, manifest, root = dataset(split)
    out = OUT / split
    out.mkdir(exist_ok=True)
    labels = {n: l.numpy() for n, l in ds.anatomical_ids.items()}
    nq = defaultdict(list)
    coverage, similarity, overlap, group_coverage, consistency = [], [], [], [], []
    directions = []
    offsets = [0]
    for i, pair in enumerate(manifest["pairs"]):
        batch = custom_collate_fn([ds[i]])
        shapes = [batch[k] for k in ("first", "second")]
        names = [s["name"][0] for s in shapes]
        assert sorted(names) == pair["meshes"]
        data = [inputs(s, "cpu") for s in shapes]
        for s, n in zip(shapes, names):
            np.testing.assert_array_equal(s["anatomical_ids"][0], labels[n])
        fields = {
            ("DINO", ""): {n: norm(s["dino"][0].numpy()) for n, s in zip(names, data)}
        }
        logits = {}
        for key, net in nets.items():
            fx, fy, lx, ly = net(*data)
            fields[key] = {n: norm(f[0].numpy()) for n, f in zip(names, (fx, fy))}
            logits[key] = {n: l.flatten().numpy() for n, l in zip(names, (lx, ly))}
        cross = SIM["identity"](names[0]) != SIM["identity"](names[1])
        sim_dirs = SIM["eligible_directions"](pair, labels) if cross else []
        for d in sim_dirs:
            a, b, cats, q = d
            for (model, seed), ff in fields.items():
                similarity.append(
                    dict(
                        source=a,
                        target=b,
                        model=model,
                        seed=seed,
                        queries=len(q),
                        categories=len(np.unique(labels[a][q])),
                        accuracy=SIM["pair_accuracy"](ff, labels, [d]),
                    )
                )
        for d in pair["directions"]:
            a, b = d["source"], d["target"]
            la, lb = labels[a], labels[b]
            raw = np.loadtxt(root / "maps" / d["map"], dtype=np.int64)
            assert raw.shape == la.shape and raw.min() >= -1 and raw.max() < len(lb)
            gt_mask = raw >= 0
            np.testing.assert_array_equal(
                gt_mask,
                shapes[names.index(a)]["partiality_mask"]
                .flatten()
                .numpy()
                .astype(bool),
            )
            mapped = np.flatnonzero(gt_mask)
            aa = mapped[lb[raw[mapped]] >= 0]
            both = aa[la[aa] >= 0]
            matrix = np.bincount(7 * la[both] + lb[raw[both]], minlength=49)
            consistency.extend(
                dict(
                    source=a,
                    target=b,
                    source_category=CATEGORIES[j // 7],
                    target_category=CATEGORIES[j % 7],
                    count=int(c),
                )
                for j, c in enumerate(matrix)
                if c
            )
            cats = np.unique(lb[lb >= 0])
            q = aa if cross and len(cats) >= 2 else aa[:0]
            gt = raw[q]
            eligible_sim = next((x[3] for x in sim_dirs if x[0] == a), mapped[:0])
            k = (len(lb) + 9) // 10
            coverage.append(
                dict(
                    source=a,
                    target=b,
                    cross_identity=cross,
                    source_vertices=len(la),
                    source_reliable=int((la >= 0).sum()),
                    target_vertices=len(lb),
                    target_reliable=int((lb >= 0).sum()),
                    target_categories=len(cats),
                    mapped=len(mapped),
                    annotated_gt=len(aa),
                    both_reliable=len(both),
                    mapped_queries=len(q),
                    without_source_annotation=int((la[q] < 0).sum()),
                    k=k,
                    guaranteed_queries=len(q) if (lb >= 0).sum() <= k else 0,
                    anatomical_queries=len(eligible_sim),
                    anatomical_category_groups=len(np.unique(la[eligible_sim])),
                )
            )
            for j, cat in enumerate(CATEGORIES):
                idx = np.flatnonzero(la == j)
                y = gt_mask[idx]
                pos = int(y.sum())
                neg = len(y) - pos
                nt = int((lb == j).sum())
                ok = min(pos, neg, nt) > 0
                meta = dict(
                    source=a, target=b, category=cat, positive=pos, negative=neg
                )
                group_coverage.append(dict(**meta, target_annotated=nt, eligible=ok))
                if ok:
                    for seed in SEEDS:
                        e2, e5 = (
                            roc_auc_score(y, logits[m, seed][a][idx])
                            for m in ("E2", "E5")
                        )
                        overlap.append(
                            dict(**meta, seed=seed, E2=e2, E5=e5, E5_minus_E2=e5 - e2)
                        )
            if not len(q):
                continue
            directions.append((a, b))
            offsets.append(offsets[-1] + len(q))
            for key, val in [
                ("source_vertex", q),
                ("target_vertex", gt),
                ("truth", lb[gt]),
            ]:
                nq[key].append(val)
            preds = {}
            for (m, seed), ff in fields.items():
                key = f"{m}_{seed}" if seed else m
                flags = wr.outcomes(ff[a], ff[b], lb, q, gt)
                pred, tie = fb.predict_categories(ff, a, b, q, lb)
                np.testing.assert_array_equal(flags[:, 0], (pred == lb[gt]) & ~tie)
                nq[key].append(flags)
                nq["prediction_" + key].append(np.where(tie, -1, pred))
                if m == "E5":
                    preds[seed] = pred
                    nq[f"guided_category_{seed}"].append(pred)
            for key, val in budget(fields["DINO", ""], a, b, lb, q, gt, preds).items():
                nq[key].append(val)
        if (i + 1) % 10 == 0:
            print(split, i + 1, "pairs", flush=True)
    for name, rows in [
        ("coverage", coverage),
        ("similarity-directions", similarity),
        ("overlap-groups", overlap),
        ("overlap-coverage", group_coverage),
        ("consistency-counts", consistency),
    ]:
        write_csv(out / (name + ".csv"), rows)
    np.savez_compressed(
        out / "query-outcomes.npz",
        direction_names=np.array(directions),
        offsets=offsets,
        **{k: np.concatenate(v) for k, v in nq.items()},
    )
    print(
        split, "finished", len(ds), "pairs", offsets[-1], "mapped queries", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="*", default=["validation", "test"])
    args = p.parse_args()
    with patch(
        "utils.geometry_util.compute_operators",
        side_effect=RuntimeError("operator cache miss"),
    ), patch(
        "utils.dino_util.compute_shape_dino_features",
        side_effect=RuntimeError("DINO cache miss"),
    ):
        networks = models()
        for split in args.splits:
            evaluate(split, networks)
