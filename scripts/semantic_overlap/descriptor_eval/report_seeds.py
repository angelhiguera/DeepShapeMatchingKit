"""Summarize matched endpoints and validation-selected checkpoints separately."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.semantic_overlap.report_expanded_rnc import METRICS, table

ROOT = Path("research-results/semantic-overlap")
OUT = ROOT / "anatomical-repeats"
ORIGINAL = ROOT / "anatomical-expanded-15200"
SEEDS = (1234,42,2027)


def csv_file(name, rows):
    with (OUT/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    curves, finals, selected = {}, {}, []
    initial, samples = set(), set()
    for seed in SEEDS:
        runs = {}
        for arm in ("E2","E3"):
            base = ORIGINAL/arm if seed==1234 else OUT/str(seed)/arm
            read=lambda file:json.loads((base/file).read_text())
            run=read("run.json")
            runs[arm]=run
            assert run["seed"]==seed and run["updates"]==15200 and run["pairs"]==94 and run["counts"]["bce"]==15200
            expected=(0,0) if arm=="E2" else (8086,7601)
            assert (run["counts"]["aux_enabled"],run["counts"].get("nonzero_aux",0))==expected
            rows=read("curve.json")
            curves[seed,arm]={(r["step"],r["split"]):r for r in rows}
            val=[r for r in rows if r["split"]=="validation"]
            assert [r["step"] for r in val]==[*range(0,15200,500),15200]
            finals[seed,arm]=val[-1]
            for metric,func in (("iou",max),("bce",min)):
                best=func(val,key=lambda r:r[metric])
                digest=run["checkpoints"].get(f"step-{best['step']}.pth")
                if seed!=1234:
                    receipt=read("selected.json")[metric]
                    assert receipt["value"]==best[metric] and receipt["step"]==best["step"]
                    digest=receipt["sha256"]
                selected.append(dict(seed=seed,arm=arm,selection=metric,step=best["step"],
                                 **{k:best[k] for k in METRICS},sha256=digest or "historical measurement only"))
        for k in ("initial_sha256","sample_order_sha256","exposures","fitting_manifest_sha256","validation_manifest_sha256","additional_sha256"):
            assert runs["E2"][k]==runs["E3"][k]
        initial.add(runs["E2"]["initial_sha256"])
        samples.add(runs["E2"]["sample_order_sha256"])
    assert len(initial)==3 and len(samples)==1
    csv_file("validation-selected.csv",selected)
    stats=[]
    for step,split in curves[1234,"E2"]:
        metrics=list(METRICS)
        if "grad_cosine" in curves[1234,"E2"][step,split]:
            metrics.extend(("bce_grad_norm","weighted_rnc_grad_norm","grad_cosine"))
        for metric in metrics:
            e2,e3=[[curves[s,arm][step,split][metric] for s in SEEDS] for arm in ("E2","E3")]
            diff=[y-x for x,y in zip(e2,e3)]
            stats.append(dict(step=step,split=split,metric=metric,e2_mean=mean(e2),e2_sd=stdev(e2),
                              e3_mean=mean(e3),e3_sd=stdev(e3),paired_mean=mean(diff),paired_sd=stdev(diff)))
    csv_file("curves-across-seeds.csv",stats)
    csv_file("paired-endpoints.csv",[dict(seed=s,metric=k,E2=finals[s,"E2"][k],E3=finals[s,"E3"][k],
             delta=finals[s,"E3"][k]-finals[s,"E2"][k]) for s in SEEDS for k in METRICS])
    fig,axes=plt.subplots(2,5,figsize=(17,6),sharex=True)
    for (metric,label),ax in zip(METRICS.items(),axes.flat):
        series=[r for r in stats if r["metric"]==metric and r["split"]=="validation"]
        for arm,color in (("e2","#1d6189"),("e3","#bb5722")):
            x=[r["step"]/1000 for r in series]
            m=[r[arm+"_mean"] for r in series]
            sd=[r[arm+"_sd"] for r in series]
            ax.plot(x,m,color=color,label=arm.upper())
            ax.fill_between(x,[a-b for a,b in zip(m,sd)],[a+b for a,b in zip(m,sd)],color=color,alpha=.15)
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y",alpha=.22)
    for ax in axes[-1]: ax.set_xlabel("Updates (thousands)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.93))
    fig.savefig(OUT/"validation-curves.png",dpi=145)
    plt.close(fig)
    end=[r for r in stats if r["step"]==15200 and r["split"]=="validation" and r["metric"] in METRICS]
    diffs=[finals[s,"E3"]["iou"]-finals[s,"E2"]["iou"] for s in SEEDS]
    sections=["# Reproducibility of the overlap improvement",
      f"At 15,200 updates, adding anatomical supervision improved validation IoU for {sum(x>0 for x in diffs)} "
      f"of three matched seeds. The mean paired change was {mean(diffs)*100:+.2f} percentage points "
      f"with a sample standard deviation of {stdev(diffs)*100:.2f} points.",
      table(["Seed","E2 IoU","E3 IoU","Paired change"],[[s,f'{finals[s,"E2"]["iou"]:.6f}',f'{finals[s,"E3"]["iou"]:.6f}',f'{d:+.6f}'] for s,d in zip(SEEDS,diffs)]),
      "## Primary endpoint",table(["Validation metric","E2 mean ± SD","E3 mean ± SD","Paired Δ ± SD"],[
         [METRICS[r["metric"]],f'{r["e2_mean"]:.4f} ± {r["e2_sd"]:.4f}',f'{r["e3_mean"]:.4f} ± {r["e3_sd"]:.4f}',f'{r["paired_mean"]:+.4f} ± {r["paired_sd"]:.4f}'] for r in end]),
      "![Validation learning curves, mean and one sample SD](validation-curves.png)",
      "## Validation-selected measurements",table(["Seed","Arm","Criterion","Update","IoU","BCE","Checkpoint saved"],[
        [r["seed"],r["arm"],r["selection"],r["step"],f'{r["iou"]:.4f}',f'{r["bce"]:.4f}',len(r["sha256"])==64] for r in selected]),
      "The nine validation pairs supply both the selection criterion and the selected-checkpoint metrics. These values have selection optimism. The historical seed retained periodic checkpoints. Its other retrospective extrema are measurements only.",
      "## Controls and interpretation",
      "Each arm saw the same 94 pairs restricted to the 24 fitting identities and the same 15,200 BCE updates. E3 received positive auxiliary loss on 7,601 updates. The original epoch-seeded sampler gives the same order across seeds. The seeds vary initialization and training randomness. Network and order digests match within each seed. Three runs on the same nine validation pairs from five identities measure seed variation, not variation across independently sampled validation populations. The anatomical annotations have no independent accuracy verification.",
      "Per-seed curves contain all fitting and validation metrics and the gradient diagnostics. The [paired endpoints](paired-endpoints.csv), [across-seed curves](curves-across-seeds.csv) and [selected checkpoint hashes](validation-selected.csv) accompany the [reproduction commands](protocol.md)."]
    (OUT/"README.md").write_text("\n\n".join(sections)+"\n")


if __name__=="__main__":
    main()
