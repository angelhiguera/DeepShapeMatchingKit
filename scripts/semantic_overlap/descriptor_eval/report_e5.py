"""Audit four-arm E5 endpoints, aggregate paired seeds and generate the comparison report."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.semantic_overlap.descriptor_eval import e4
from scripts.semantic_overlap.descriptor_eval.e5 import ARMS, OUT, evidence
from scripts.semantic_overlap.descriptor_eval.score import FRACTIONS, sha, write_csv
from scripts.semantic_overlap.report_expanded_rnc import METRICS, table

SEEDS = e4.SEEDS
STEPS = [*range(0, 15200, 500), 15200]
COLORS = ("#405e80", "#c25d23", "#418462", "#7849a0")
DESC = {"geodesic":"Direct geodesic error", "exact":"Exact nearest neighbor",
        **{f"recall_{k}":f"Recall at {k}% of target" for k in FRACTIONS}}
SPLITS = ("validation", "annotated_fitting", "full_fitting")


def read(path):
    return json.loads(path.read_bytes())


def describe(values):
    return f"{mean(values):.4f} ± {stdev(values):.4f}"


def descriptor(seed, arm, root=None):
    if root is None:
        root = OUT if arm == "E5" else e4.OUT
    with (root/f"descriptor-{seed}-{arm}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 18 and all(int(r["seed"]) == seed and r["arm"] == arm for r in rows)
    queries = sum(int(r["queries"]) for r in rows)
    assert queries == 13594
    return {k:sum(float(r[k])*int(r["queries"]) for r in rows)/queries for k in DESC}


def verify_checkpoints(folder, seed, run, selected):
    binaries = Path("results/semantic_overlap") / folder.relative_to(e4.ROOT)
    expected = {name:(int(name[5:-4]), digest) for name,digest in run["checkpoints"].items()}
    assert sorted(step for step,_ in expected.values()) == [2500,5000,7500,10000,12500,15000,15200]
    for v in selected.values():
        expected[v["file"]] = (v["step"],v["sha256"])
    result = []
    for name,(step,h) in expected.items():
        path = binaries/name
        assert sha(path) == h
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["iter"] == step
        assert {int(x["step"]) for x in state["optimizers"]["semantic_overlap_net"]["state"].values()} == {step}
        assert state["schedulers"]["semantic_overlap_net"]["last_epoch"] == step
        result.append(dict(seed=seed, file=name, step=step, sha256=h))
    assert read(folder/"checkpoint-hashes.json") == run["checkpoints"]
    return result


def verify_exposures(folder, seed, run):
    counts = run["counts"]
    assert counts["bce"] == counts["annotated_pair"] == counts["aux_enabled"] == 15200
    measured = read(folder/"aux-exposures.json")
    root = OUT.parent
    original = read(root/"anatomical-expansion-v1/pair-supervision.json")["fitting"]
    extra = read(root/"anatomical-expansion-v2/pair-supervision.json")["additional_fitting"]
    totals = Counter()
    for p in original+extra:
        key = "|".join(p["meshes"])
        n = run["exposures"][key]
        actual = measured[key]
        assert actual.get("positive",0)+actual.get("zero",0) == n
        assert actual["informative"] == n*p["informative"]
        ties = [d["counts"]["tie_only"] for d in p["directions"]]
        assert actual["tie_only_pair"] == n * int(any(ties) and not p["informative"])
        assert actual["tie_only_anchors"] == n*sum(ties)
        assert actual["directions_with_tie_only_anchors"] == n*sum(t>0 for t in ties)
        totals.update(actual)
    assert len(measured)==94 and totals["positive"]==counts["nonzero_aux"]
    return dict(seed=seed,bce=counts["bce"],aux_enabled=counts["aux_enabled"],**totals)


def plot_curves(curves, split):
    fig,axes = plt.subplots(2,5,figsize=(17,6.4),sharex=True)
    for (key,label),ax in zip(METRICS.items(),axes.flat):
        for arm,color in zip(ARMS,COLORS):
            vals=np.array([[r[key] for r in curves[s,arm,split]] for s in SEEDS])
            m,sd=vals.mean(axis=0),vals.std(axis=0,ddof=1)
            x=np.array(STEPS)/1000
            ax.plot(x,m,color=color,label=arm)
            ax.fill_between(x,m-sd,m+sd,color=color,alpha=.12)
        ax.set_title(label,fontsize=10)
        ax.grid(axis="y",alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel("Updates (thousands)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False)
    fig.tight_layout(rect=(0,0,1,.93))
    fig.savefig(OUT/f"curves-{split}.png",dpi=140)
    plt.close(fig)


def plot_recall(data):
    fig,ax=plt.subplots(figsize=(7,4.5))
    for arm,color in zip(ARMS,COLORS):
        vals=np.array([[data["validation",s,arm][f"recall_{p}"] for p in FRACTIONS] for s in SEEDS])*100
        m,sd=vals.mean(axis=0),vals.std(axis=0,ddof=1)
        ax.plot(FRACTIONS,m,color=color,marker="o",label=arm)
        ax.fill_between(FRACTIONS,m-sd,m+sd,color=color,alpha=.12)
    ax.set_xscale("log")
    ax.set_xticks(FRACTIONS,labels=[str(k) for k in FRACTIONS])
    ax.set(xlabel="Target vertices retained (%)",ylabel="Ground-truth recall (%)")
    ax.grid(alpha=.22)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"recall.png",dpi=150)
    plt.close(fig)


def compare(split, metrics, data, paired, summary):
    result=[]
    for k,label in metrics.items():
        by_arm={arm:[data[split,s,arm][k] for s in SEEDS] for arm in ARMS}
        deltas={arm:[a-b for a,b in zip(by_arm["E5"],by_arm[arm])] for arm in e4.ARMS}
        aggregate=dict(split=split,metric=k)
        for group,values in {**by_arm,**{f"E5_minus_{a}":v for a,v in deltas.items()}}.items():
            aggregate[group+"_mean"]=mean(values)
            aggregate[group+"_sample_sd"]=stdev(values)
        summary.append(aggregate)
        for i,s in enumerate(SEEDS):
            paired.append(dict(split=split,metric=k,seed=s,**{a:v[i] for a,v in by_arm.items()},
                          **{f"E5_minus_{a}":v[i] for a,v in deltas.items()}))
        result.append([label,*(describe(by_arm[a]) for a in ARMS),describe(deltas["E3"])])
    return table(["Metric",*ARMS,"Paired E5 − E3"],result)


def main():
    data,curves={},{}
    checkpoints,exposures,selected,controls=[],[],[],[]
    for seed in SEEDS:
        folder=evidence(seed,"E5")
        e5_run=read(folder/"run.json")
        assert e5_run["seed"]==seed and e5_run["arm"]=="E5" and e5_run["updates"]==15200
        assert e5_run["pairs"]==94 and sum(e5_run["exposures"].values())==15200
        checkpoints.extend(verify_checkpoints(folder,seed,e5_run,read(folder/"selected.json")))
        exposures.append(verify_exposures(folder,seed,e5_run))
        refs=read(folder/"full-fitting-references.json")
        for arm in ARMS:
            path=evidence(seed,arm)
            run=read(path/"run.json")
            for key in ("seed","updates","pairs","initial_sha256","sample_order_sha256","exposures",
                        "fitting_manifest_sha256","validation_manifest_sha256","additional_sha256"):
                assert e5_run[key]==run[key], (seed,arm,key)
            controls.append(dict(seed=seed,arm=arm,job=run["job"],initial_sha256=run["initial_sha256"],
                                 sample_order_sha256=run["sample_order_sha256"],sample_counts_match=True))
            series=read(path/"curve.json")
            for split in SPLITS[:2]:
                rows=[r for r in series if r["split"]==split]
                assert [r["step"] for r in rows]==STEPS
                curves[seed,arm,split]=rows
                data[split,seed,arm]=rows[-1].copy()
            if arm=="E5":
                full,=[r for r in series if r["split"]=="full_fitting" and r["step"]==15200]
                directional=folder/"full_fitting-15200.json"
            else:
                full=refs[arm]["metrics"]
                assert refs[arm]["checkpoint_sha256"]==run["checkpoints"]["step-15200.pth"]
                directional=folder/f"full_fitting-{arm}-15200.json"
            rows=read(directional)
            assert len(rows)==188 and len({(r["pair"],r["source"]) for r in rows})==188
            common_rows=read(path/"annotated_fitting-15200.json")
            lookup={(r["pair"],r["source"]):r for r in rows}
            for r in common_rows:
                repeated=lookup[r["pair"],r["source"]]
                for k in ("bce","iou","anatomical_rnc"):
                    assert np.isclose(repeated[k],r[k],rtol=1e-4,atol=2e-6),(seed,arm,k)
            data["full_fitting",seed,arm]=full
            data["validation",seed,arm].update(descriptor(seed,arm))
            receipts=read(path/"selected.json") if (path/"selected.json").is_file() else {}
            for k,fn in (("iou",max),("bce",min)):
                best=fn(curves[seed,arm,"validation"],key=lambda r:r[k])
                if k in receipts:
                    assert best["step"]==receipts[k]["step"] and best[k]==receipts[k]["value"]
                selected.append(dict(seed=seed,arm=arm,criterion=k,step=best["step"],value=best[k],
                            sha256=receipts.get(k,{}).get("sha256",run["checkpoints"].get(f"step-{best['step']}.pth",""))))
    write_csv(OUT/"checkpoint-verification.csv",checkpoints)
    write_csv(OUT/"matched-controls.csv",controls)
    write_csv(OUT/"exposures.csv",exposures)
    write_csv(OUT/"validation-selected.csv",selected)
    paired,summary=[],[]
    tables={split:compare(split,METRICS,data,paired,summary) for split in SPLITS}
    direct=compare("validation",DESC,data,paired,summary)
    write_csv(OUT/"paired-endpoints.csv",paired)
    write_csv(OUT/"endpoint-summary.csv",summary)
    for split in SPLITS[:2]:
        plot_curves(curves,split)
    plot_recall(data)
    seed_table=table(["Seed",*ARMS,"E5 − E3"],[[s,*(f'{data["validation",s,a]["iou"]:.5f}' for a in ARMS),
                     f'{data["validation",s,"E5"]["iou"]-data["validation",s,"E3"]["iou"]:+.5f}'] for s in SEEDS])
    sections=["# E5 full anatomical supervision",
        "Expanding anatomical supervision from 50 to 94 fitting pairs improved mean validation anatomical ranking and descriptor retrieval. E3 retained the highest mean validation overlap IoU. E5 led all four arms on mean strict anatomical agreement, direct geodesic error and Recall@K at each budget from 1% through 50%.",
        "Seed 42 accounted for the mean reduction in geodesic error and the mean gains at the 1%, 5% and 10% recall budgets. On each of those measures, seeds 1234 and 2027 favored E3. At the 50% budget all three seeds favored E5. The paired results therefore support a consistent gain at the broadest nontrivial retrieval budget and a seed-dependent result at tighter budgets.",
        "## Validation IoU at 15,200 updates",seed_table,
        "The metric tables give means and sample standard deviations across the three matched seeds. Paired differences are E5 minus the baseline. Smaller BCE, anatomical loss and geodesic error indicate improvement. Predicted positive fraction describes output prevalence.",
        "## Reserved validation",tables["validation"],"![Validation learning curves](curves-validation.png)",
        "## Unrestricted direct correspondence",direct,"![Recall at fixed target budgets](recall.png)",
        "The four frozen queries and ground-truth vertices use the same camera and cosine scale in each panel. "+
        " · ".join(f"[Seed {s}](heatmaps-{s}.png)" for s in SEEDS),
        "## Common 50 fitting pairs",tables["annotated_fitting"],"![Common fitting learning curves](curves-annotated_fitting.png)",
        "## All 94 fitting pairs",tables["full_fitting"],
        "Each arm's three fixed checkpoints were evaluated against the same full anatomical targets. E5 gained 0.0061 in mean strict agreement over E3 on the original 50 fitting pairs and 0.0609 on all 94. The latter includes the 44 pairs that first supplied anatomical supervision in E5. Both are in-sample diagnostics.",
        "## Measured E5 exposures",table(["Seed","BCE","Aux enabled","Positive loss","Zero loss","Ordinal pair","Tie-only pair","Tie-only anchor exposures"],
        [[r["seed"],r["bce"],r["aux_enabled"],r["positive"],r["zero"],r["informative"],r["tie_only_pair"],r["tie_only_anchors"]] for r in exposures]),
        "The epoch-indexed sampler used the same pair order in all runs. The four fitting pairs with an empty endpoint account for the 646 zero-loss updates in each seed. The 721,062 tie-only anchor exposures occurred within sampled pairs that also contained informative anchors.",
        "All three jobs completed with exit code zero. Initial parameter hashes matched each seed's E2, E3 and E4 runs. Sample-order digests, per-pair exposure counts and manifest hashes matched as well. All 27 periodic, endpoint and validation-selected E5 checkpoint files passed SHA-256, optimizer-step and scheduler-step checks. [Marvin accounting](slurm-accounting.txt) · [Checkpoint verification](checkpoint-verification.csv)",
        "The validation population comprises nine fixed pairs across five identities. Seed variation does not quantify variation across validation populations. The annotations have no independent anatomical accuracy assessment. Validation-selected extrema reuse the selection sample.",
        "[Protocol and limitations](protocol.md) · [Paired changes against every baseline](paired-endpoints.csv) · [Endpoint means and SDs](endpoint-summary.csv) · [Validation selections](validation-selected.csv) · [Training controls](matched-controls.csv) · [Coverage and gallery](../anatomical-expansion-v2/README.md)"]
    (OUT/"README.md").write_text("\n\n".join(sections)+"\n")


if __name__=="__main__":
    main()
