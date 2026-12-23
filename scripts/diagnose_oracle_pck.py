"""Select extreme PartialSMAL matches and recover their two target vertex IDs."""

import argparse
import csv
import hashlib
import pickle
from pathlib import Path

import numpy as np


RESULTS = Path("research-results/dino-wacc0-oracle-pck")
DIAGNOSTICS = RESULTS / "diagnostics"


def select_cases(archive):
    delta = archive["point"].astype(float) - archive["point_oracle_restricted"]
    eligible = np.flatnonzero(archive["gt_target_in_mask"])
    directions, offsets = archive["directions"], archive["offsets"]
    cases = []
    for group, sign, limit in [("gain", 1, 12), ("loss", -1, 4)]:
        seen = set()
        for row in eligible[np.argsort(-sign * delta[eligible], kind="stable")]:
            i = np.searchsorted(offsets, row, side="right") - 1
            y, x = directions[i]
            pair = tuple(sorted((x, y)))
            if pair in seen or sign * delta[row] <= 0:
                continue
            seen.add(pair)
            cases.append(
                dict(
                    case=f"{group}-{len(seen):02}",
                    direction=int(i),
                    archive_row=int(row),
                    source_y=y,
                    target_x=x,
                    query=int(archive["source_vertex"][row]),
                    gt=int(archive["gt_target_vertex"][row]),
                    point_error=float(archive["point"][row]),
                    restricted_error=float(archive["point_oracle_restricted"][row]),
                    improvement=delta[row],
                )
            )
            if len(seen) == limit:
                break
    return cases


def recover(archive, saved_point):
    import torch
    from datasets import build_dataset, build_dataloader
    from models import build_model
    from scripts.evaluate_oracle_pck import CHECKPOINT_SHA256, VARIANTS
    from utils import set_random_seed
    from utils.logger import AvgTimer
    from utils.options import parse
    from utils.tensor_util import to_numpy

    opt = parse(
        "options/echo_match/test/echo_match_psmal_dino.yaml",
        Path.cwd(),
        is_train=False,
        override_path="options/echo_match/overrides/wacc0_oracle.yaml",
    )
    if (
        hashlib.sha256(Path(opt["path"]["resume_state"]).read_bytes()).hexdigest()
        != CHECKPOINT_SHA256
    ):
        raise ValueError("Checkpoint differs from the original oracle")
    opt["dist"] = False
    set_random_seed(opt["manual_seed"])
    dataset_opt = opt["datasets"]["test_dataset"]
    dataset_opt["num_worker"] = 0
    dataset = build_dataset(dataset_opt)
    model = build_model(opt)
    model.eval()
    with saved_point.open("rb") as stream:
        original = pickle.load(stream)
    cases = select_cases(archive)
    by_direction = {}
    for case in cases:
        by_direction.setdefault(case["direction"], []).append(case)
    subset = torch.utils.data.Subset(dataset, list(by_direction))
    with torch.no_grad():
        for i, data in zip(by_direction, build_dataloader(subset, dataset_opt, phase="test")):
            x, y = data["first"], data["second"]
            assert (y["name"][0], x["name"][0]) == tuple(archive["directions"][i])
            maps = model.validate_single(data, AvgTimer())["p2p_variants"]
            point = np.asarray(original[i]).reshape(-1)
            np.testing.assert_array_equal(point, to_numpy(maps["point"]))
            restricted = to_numpy(maps["point_oracle_restricted"])
            dist, mask = to_numpy(x["dist"]), to_numpy(x["partiality_mask"]).astype(bool)
            span = slice(*archive["offsets"][i : i + 2])
            cy, cx = to_numpy(y["corr"]), to_numpy(x["corr"])
            np.testing.assert_array_equal(cy, archive["source_vertex"][span])
            np.testing.assert_array_equal(cx, archive["gt_target_vertex"][span])
            for name, prediction in zip(VARIANTS, (point, restricted)):
                np.testing.assert_array_equal(dist[cx, prediction[cy]], archive[name][span])
            for case in by_direction[i]:
                q = case["query"]
                case.update(
                    point=int(point[q]),
                    restricted=int(restricted[q]),
                    point_in_mask=int(mask[point[q]]),
                    restricted_in_mask=int(mask[restricted[q]]),
                    gt_in_mask=int(mask[case["gt"]]),
                )
                assert case["gt_in_mask"] and case["restricted_in_mask"]
    DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    with (DIAGNOSTICS / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, cases[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saved-point", type=Path, required=True, help="Original oracle run p2p.pkl"
    )
    args = parser.parse_args()
    with np.load(RESULTS / "geodesic_errors.npz") as archive:
        recover(archive, args.saved_point)
