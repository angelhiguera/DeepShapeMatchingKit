"""Frozen E2/E5 controls for the DINO refinement ablation."""
from pathlib import Path
import hashlib
import json

ROOT = Path("research-results/semantic-overlap")
OUT = ROOT / "e7-e8-dino"
PARITY = ("seed", "pairs", "updates", "fitting_manifest_sha256", "validation_manifest_sha256",
          "additional_sha256", "sample_order_sha256", "exposures")


def historical(seed, arm):
    if arm == "E5":
        return ROOT / "e5-full-anatomical" / str(seed)
    if arm != "E2":
        raise ValueError(arm)
    folder = ROOT / "anatomical-expanded-15200" if seed == 1234 else ROOT / "anatomical-repeats" / str(seed)
    return folder / arm


def verify_fields(actual, reference, fields):
    for field in fields:
        if actual[field] != reference[field]:
            raise ValueError(f"{field} differs from the frozen reference")


def verify_run(run):
    for arm in ("E2", "E5"):
        reference = json.loads((historical(run["seed"], arm) / "run.json").read_bytes())
        verify_fields(run, reference, PARITY)


def initialization(net, seed):
    # Reconstruct the historical state from the actual common parameters.
    digest = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        if name.startswith("overlap_head.dino_projection."):
            continue
        if name == "overlap_head.refine.0.weight":
            value = value[:, :-net.overlap_head.dino_projection.out_features]
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    for arm in ("E2", "E5"):
        reference = json.loads((historical(seed, arm) / "run.json").read_bytes())
        if digest.hexdigest() != reference["initial_sha256"]:
            raise ValueError(f"Common initial weights differ from {arm} seed {seed}")
    return dict(historical_weights_sha256=digest.hexdigest(),
                parameters=sum(p.numel() for p in net.parameters()),
                projection_parameters=sum(p.numel() for p in net.overlap_head.dino_projection.parameters()))
