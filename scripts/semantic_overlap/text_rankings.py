"""Measure FG-CLIP rankings for a reviewed or provisional pilot vocabulary."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from export_annotation import encode
from local_batch import REVISION


def analyze(pilot, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = set()
    for path in sorted((pilot/"bundles").iterdir()):
        review = pilot/"reviews"/(path.name+".json")
        if not review.exists():
            review = pilot/"proposals"/review.name
        rows = json.loads(review.read_text())["regions"]
        names.update(r["label"] for r in rows if r["status"]=="named")
    vocab = sorted(names)
    probes = sorted({"neck","shoulder"} - names)
    labels = vocab + probes
    vectors = encode(labels, REVISION)
    matrix = vectors @ vectors.T
    out.mkdir(parents=True, exist_ok=True)
    for count, suffix in [(len(vocab),"pilot"),(len(labels),"with_probes")]:
        with (out/f"text_cosines_{suffix}.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["label",*labels[:count]])
            for i,label in enumerate(labels[:count]):
                writer.writerow([label,*matrix[i,:count].tolist()])
    fig,ax=plt.subplots(figsize=(8,7),layout="constrained")
    im=ax.imshow(matrix[:len(vocab),:len(vocab)],vmin=0,vmax=1,cmap="viridis")
    ax.set_xticks(range(len(vocab)),vocab,rotation=55,ha="right")
    ax.set_yticks(range(len(vocab)),vocab)
    fig.colorbar(im,ax=ax,label="Cosine similarity")
    ax.set_title("FG-CLIP similarities among pilot part names")
    fig.savefig(out/"text_cosines.png",dpi=160)
    plt.close(fig)
    for i,name in enumerate(vocab):
        order=[j for j in np.argsort(-matrix[i,:len(vocab)]) if j!=i][:3]
        print(name, [(vocab[j],round(float(matrix[i,j]),4)) for j in order])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    analyze(a.pilot,a.out)
