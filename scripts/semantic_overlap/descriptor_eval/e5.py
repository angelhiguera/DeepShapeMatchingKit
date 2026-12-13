"""Measure E5 with the original unrestricted CPU descriptor and plotting code."""
import argparse
from pathlib import Path

from scripts.semantic_overlap.descriptor_eval import e4

OUT = e4.ROOT / "e5-full-anatomical"
CACHE = Path("results/semantic_overlap/e5-descriptors")
ARMS = (*e4.ARMS, "E5")


def evidence(seed, arm):
    return OUT / str(seed) if arm == "E5" else e4.evidence(seed, arm)


def main(seeds):
    CACHE.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        e4.measure(seed, "E5", folder=evidence(seed, "E5"), out=OUT, cache=CACHE)
        e4.heatmap(seed, ARMS, OUT, {arm: CACHE if arm == "E5" else e4.CACHE for arm in ARMS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, choices=e4.SEEDS, default=e4.SEEDS)
    main(p.parse_args().seeds)
