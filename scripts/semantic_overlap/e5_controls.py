"""Verify matching against the frozen arms and score their fixed endpoints on all 94 pairs."""
from pathlib import Path
import torch

from scripts.semantic_overlap.expanded_rnc import NET, evaluate, read, sha, write

ROOT = Path("research-results/semantic-overlap")


def references(seed):
    if seed == 1234:
        base = ROOT / "anatomical-expanded-15200"
    else:
        base = ROOT / "anatomical-repeats" / str(seed)
    folders = {arm: base / arm for arm in ("E2", "E3")}
    folders["E4"] = ROOT / "e4-fine-semantic" / str(seed)
    return {arm: read(folder / "run.json") for arm, folder in folders.items()}


def finish(model, training, out, seed):
    current = read(out / "run.json")
    scores = {}
    for arm, reference in references(seed).items():
        for key in ("seed", "pairs", "updates", "initial_sha256", "sample_order_sha256",
                    "exposures", "fitting_manifest_sha256", "validation_manifest_sha256", "additional_sha256"):
            if current[key] != reference[key]:
                raise ValueError(f"{arm} seed {seed}: mismatched {key}")
        checkpoint = Path(reference["output"]) / "step-15200.pth"
        expected = reference["checkpoints"][checkpoint.name]
        if sha(checkpoint) != expected:
            raise ValueError(f"Fixed checkpoint hash mismatch for {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu")
        assert state["iter"] == 15200
        model.networks[NET].load_state_dict(state["networks"][NET])
        metrics, rows = evaluate(model, training, True)
        scores[arm] = dict(metrics=metrics, checkpoint_sha256=expected)
        write(out / f"full_fitting-{arm}-15200.json", rows)
    write(out / "full-fitting-references.json", scores)
