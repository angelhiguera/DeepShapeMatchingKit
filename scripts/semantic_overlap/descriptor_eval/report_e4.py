"""Audit E4 controls and summarize primary endpoints, selected metrics, and descriptor quality."""
from collections import defaultdict
import csv
import json
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from scripts.semantic_overlap.descriptor_eval.e4 import ARMS, OUT, SEEDS, evidence
from scripts.semantic_overlap.descriptor_eval.score import DIRECT, FRACTIONS, write_csv
from scripts.semantic_overlap.report_expanded_rnc import METRICS, table


def read(path):
    return json.loads(path.read_text())


def stats(values):
    return f"{mean(values):.4f} ± {stdev(values):.4f}"


def main():
    curves={}; selected=[]; exposure=[]; descriptors={}
    for seed in SEEDS:
        runs={}
        for arm in ARMS:
            folder=evidence(seed,arm)
            runs[arm]=run=read(folder/"run.json")
            assert run["seed"]==seed and run["updates"]==15200 and run["pairs"]==94 and run["counts"]["bce"]==15200
            rows=read(folder/"curve.json")
            val=[r for r in rows if r["split"]=="validation"]
            assert [r["step"] for r in val]==[*range(0,15200,500),15200]
            curves[seed,arm]=val
            for key,fn in (("iou",max),("bce",min)):
                best=fn(val,key=lambda r:r[key])
                receipt=run["checkpoints"].get(f"step-{best['step']}.pth","historical metric only")
                if (folder/"selected.json").exists():
                    entry=read(folder/"selected.json")[key]
                    assert best["step"]==entry["step"] and best[key]==entry["value"]
                    receipt=entry["sha256"]
                selected.append(dict(seed=seed,arm=arm,criterion=key,step=best["step"],sha256=receipt,
                                     **{k:best[k] for k in METRICS}))
            with (OUT/f"descriptor-{seed}-{arm}.csv").open() as stream: desc=list(csv.DictReader(stream))
            nq=sum(int(r["queries"]) for r in desc)
            assert len(desc)==18 and nq==13594
            descriptors[seed,arm]={k:sum(float(r[k])*int(r["queries"]) for r in desc)/nq
                                   for k in ("geodesic","exact",*(f"recall_{i}" for i in FRACTIONS))}
            if seed==1234 and arm!="E4":
                with (DIRECT/"aggregate.csv").open() as stream:
                    old={int(r["percent"]):r for r in csv.DictReader(stream) if r["method"]==arm}
                d=descriptors[seed,arm]
                assert abs(d["geodesic"]-float(old[100]["geodesic_error"]))<1e-8
                for pct in FRACTIONS:
                    assert abs(d[f"recall_{pct}"]-float(old[pct]["retention"]))<1e-8
        for key in ("initial_sha256","sample_order_sha256","exposures","fitting_manifest_sha256","validation_manifest_sha256","additional_sha256"):
            assert runs["E2"][key]==runs["E3"][key]==runs["E4"][key]
        assert runs["E4"]["counts"]["aux_enabled"]==runs["E3"]["counts"]["aux_enabled"]==8086
        exposure.append(dict(seed=seed,**runs["E4"]["counts"]))
    write_csv(OUT/"validation-selected.csv",selected)
    write_csv(OUT/"exposures.csv",exposure)
    write_csv(OUT/"descriptor-endpoints.csv",[dict(seed=s,arm=a,**descriptors[s,a]) for s in SEEDS for a in ARMS])
    metrics=dict(METRICS,geodesic="Direct geodesic error",exact="Exact NN",**{f"recall_{p}":f"Recall at {p}% of target" for p in FRACTIONS})
    records={k:{(s,a):{**curves[s,a][-1],**descriptors[s,a]}[k] for s in SEEDS for a in ARMS} for k in metrics}
    comparison=[]
    for k,data in records.items():
        for seed in SEEDS:
            v=[data[seed,a] for a in ARMS]
            comparison.append(dict(metric=k,seed=seed,**dict(zip(ARMS,v)),e4_minus_e3=v[2]-v[1],e4_minus_e2=v[2]-v[0]))
    write_csv(OUT/"paired-endpoints.csv",comparison)
    summary=[]
    for k,data in records.items():
        row={"metric":k}
        for a in ARMS:
            vals=[data[s,a] for s in SEEDS]
            row[a+"_mean"]=mean(vals);row[a+"_sd"]=stdev(vals)
        for a in ("E2","E3"):
            delta=[data[s,"E4"]-data[s,a] for s in SEEDS]
            row["E4_minus_"+a+"_mean"]=mean(delta);row["E4_minus_"+a+"_sd"]=stdev(delta)
        summary.append(row)
    write_csv(OUT/"endpoint-summary.csv",summary)
    def metric_table(keys):
        return table(["Metric","E2 mean ± SD","E3 mean ± SD","E4 mean ± SD","Paired E4 − E3"],[
            [metrics[k],*(stats([records[k][s,a] for s in SEEDS]) for a in ARMS),
             stats([records[k][s,"E4"]-records[k][s,"E3"] for s in SEEDS])] for k in keys])
    colors=("#255680","#bd5726","#307651")
    fig,axes=plt.subplots(2,5,figsize=(17,6),sharex=True)
    for (k,label),ax in zip(METRICS.items(),axes.flat):
        for arm,color in zip(ARMS,colors):
            y=np.array([[r[k] for r in curves[s,arm]] for s in SEEDS])
            x=np.array([r["step"] for r in curves[1234,arm]])/1000
            m=y.mean(axis=0);sd=y.std(axis=0,ddof=1)
            ax.plot(x,m,color=color,label=arm);ax.fill_between(x,m-sd,m+sd,color=color,alpha=.12)
        ax.set_title(label,fontsize=10);ax.grid(axis="y",alpha=.22)
    for ax in axes[-1]: ax.set_xlabel("Updates (thousands)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(OUT/"overlap-curves.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    for arm,color in zip(ARMS,colors):
        y=np.array([[descriptors[s,arm][f"recall_{p}"] for p in FRACTIONS] for s in SEEDS])*100
        m=y.mean(axis=0);sd=y.std(axis=0,ddof=1)
        ax.plot(FRACTIONS,m,color=color,marker="o",label=arm);ax.fill_between(FRACTIONS,m-sd,m+sd,color=color,alpha=.15)
    ax.set_xscale("log");ax.set_xticks(FRACTIONS,labels=[str(p) for p in FRACTIONS]);ax.set(xlabel="Target vertices retained (%)",ylabel="Ground-truth recall (%)")
    ax.grid(alpha=.22);ax.legend();fig.tight_layout();fig.savefig(OUT/"recall.png",dpi=150);plt.close(fig)
    sections=["# Fine-grained Semantic RnC",
        "E3 had the highest mean overlap IoU and the lowest mean direct geodesic error across the three seeds. E4 beat E3 on both measures for seed 42. E3 retained the true vertex more often within the top 10% of targets at all three seeds. At the smallest 1% budget the mean recalls were nearly identical.",
        "## Primary endpoint",
        "Seed-matched comparisons at 15,200 optimizer updates. All dispersions are sample standard deviations across seeds.",
        table(["Seed","E2 IoU","E3 IoU","E4 IoU","E4 − E3"],[[s,*(f'{records["iou"][s,a]:.4f}' for a in ARMS),f'{records["iou"][s,"E4"]-records["iou"][s,"E3"]:+.4f}'] for s in SEEDS]),
        metric_table(METRICS),"![Validation learning curves](overlap-curves.png)",
        "The anatomical loss and strict agreement above use the original seven-node graph as common diagnostics for all three arms. E4 optimizes the separate FG-CLIP fine-name loss. Its scale depends on the number, sizes and ranks of the fine-name groups and does not support a direct numerical comparison with graph loss.",
        "## Direct correspondence",metric_table(descriptors[1234,"E2"]),"![Recall curves](recall.png)",
        "The 13,594 mapped queries from both directions of nine validation pairs use unrestricted target sets. Each seed has its own full score on the same queries. Heatmaps use the four previously published source and ground-truth vertex IDs unchanged. Stars mark queries and rings mark true targets.",
        " · ".join(f"[Seed {s} heatmaps](heatmaps-{s}.png)" for s in SEEDS),
        "## Validation-selected checkpoints",table(["Seed","Arm","Criterion","Update","IoU","BCE"],[[r["seed"],r["arm"],r["criterion"],r["step"],f'{r["iou"]:.4f}',f'{r["bce"]:.4f}'] for r in selected]),
        "Checkpoint selection and its measurement share the same validation pairs. Historical seed-1234 extrema are recorded even when the corresponding weights were never saved. [Selection receipts](validation-selected.csv)",
        "## Eligibility and limitations","Vertex eligibility matched E3 exactly on all 95 meshes. The fitting set has 379 eligible original regions pooled into 363 within-mesh groups. Validation has 95 regions pooled into 92 groups. Two fitting meshes have no eligible vertices. Each seed received 15,200 BCE updates, 8,086 annotated pair exposures and 7,601 positive E4 auxiliary losses (50.01% of updates). Across splits the frozen vocabulary contains 138 distinct canonical names. [Per-seed effective auxiliary exposures](exposures.csv)",
        "These results measure seed variation on the same nine pairs and five validation identities. The fine names were derived from the existing descriptions, with no independent verification of their anatomical accuracy. This experiment uses the original frozen refinement throughout.",
        "[Protocol and reproduction commands](protocol.md) · [Endpoint statistics](endpoint-summary.csv) · [Paired per-seed results](paired-endpoints.csv)"]
    (OUT/"README.md").write_text("\n\n".join(sections)+"\n")


if __name__=="__main__":
    main()
