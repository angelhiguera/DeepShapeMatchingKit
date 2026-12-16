"""Summarize frozen raw outcomes without pooling pairs, categories or logits across groups."""

import csv
from collections import Counter, defaultdict
from statistics import mean, stdev
import matplotlib.pyplot as plt

import numpy as np

from evaluate import OUT, CATEGORIES, DISTANCES, SEEDS, wr, fb, write_csv
from scripts.semantic_overlap.descriptor_eval import region_error_severity as severity


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def groups(rows, keys):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def species(name):
    return name.split("_")[2]


def report(split):
    path = OUT / split
    cov, sim, over, conf = [
        csv_rows(path / (k + ".csv"))
        for k in (
            "coverage",
            "similarity-directions",
            "overlap-groups",
            "consistency-counts",
        )
    ]
    archive = np.load(path / "query-outcomes.npz", allow_pickle=False)
    names = archive["direction_names"]
    source = np.repeat(names[:, 0], np.diff(archive["offsets"]))
    raw = {k: archive[k] for k in archive.files}
    rows = []
    coverage = []
    confusions = []
    mismatches = []
    category_coverage = []
    models = [("DINO", "")] + [(m, str(s)) for m in ["E2", "E5"] for s in SEEDS]
    for scope in ["all", *sorted({species(r["source"]) for r in cov})]:

        def keep(n):
            return scope == "all" or species(n) == scope

        def scoped(data):
            return [r for r in data if keep(r["source"])]

        def row(protocol, metric, model, seed, value, denom, category="all"):
            rows.append(
                dict(
                    split=split,
                    source_species=scope,
                    protocol=protocol,
                    metric=metric,
                    category=category,
                    model=model,
                    seed=seed,
                    value=value,
                    denominator=denom,
                )
            )

        c = scoped(cov)
        subset = np.asarray([keep(n) for n in source])
        truth = raw["truth"][subset]
        q = len(truth)
        assert q == sum(int(r["mapped_queries"]) for r in c)
        unique = {r["source"]: r for r in c}

        def total(k):
            return sum(int(r[k]) for r in c)

        def pair(r):
            return tuple(sorted([r["source"], r["target"]]))

        eligible = [r for r in c if int(r["anatomical_queries"])]
        gg = scoped(over)
        once = [r for r in gg if r["seed"] == str(SEEDS[0])]
        coverage.append(
            dict(
                split=split,
                source_species=scope,
                source_meshes=len(unique),
                unique_source_vertices=sum(
                    int(r["source_vertices"]) for r in unique.values()
                ),
                unique_reliable_vertices=sum(
                    int(r["source_reliable"]) for r in unique.values()
                ),
                pairs=len({pair(r) for r in c}),
                directions=len(c),
                mapped=total("mapped"),
                both_reliable=total("both_reliable"),
                similarity_pairs=len({pair(r) for r in eligible}),
                similarity_directions=len(eligible),
                similarity_category_directions=total("anatomical_category_groups"),
                similarity_queries=total("anatomical_queries"),
                mapped_annotated_gt=total("annotated_gt"),
                retrieval_directions=sum(int(r["mapped_queries"]) > 0 for r in c),
                retrieval_queries=q,
                retrieval_without_source_label=total("without_source_annotation"),
                guaranteed_queries=total("guaranteed_queries"),
                overlap_groups=len(once),
                overlap_positive=sum(int(r["positive"]) for r in once),
                overlap_negative=sum(int(r["negative"]) for r in once),
            )
        )
        for (m, s), rs in groups(scoped(sim), ["model", "seed"]).items():
            pair_scores = defaultdict(list)
            for r in rs:
                pair_scores[pair(r)].append(float(r["accuracy"]))
            row(
                "anatomical-similarity",
                "accuracy_pct",
                m,
                s,
                100 * mean(mean(v) for v in pair_scores.values()),
                len(pair_scores),
            )
        for m, s in models:
            key = f"{m}_{s}" if s else m
            flags = raw[key][subset]
            for metric, v in wr.percentages(flags).items():
                row("within-region-retrieval", metric, m, s, v, q)
            if m == "E5":
                row(
                    "within-region-retrieval",
                    "both_correct",
                    wr.HYBRID,
                    s,
                    100 * np.mean(flags[:, 0] & raw["DINO"][subset, 1]),
                    q,
                )
            distances, pairs = severity.tabulate(
                truth, raw["prediction_" + key][subset], dict(model=m, seed=s)
            )
            for r in distances:
                row(
                    "region-error-severity",
                    f"{r['population']}_{r['distance']}",
                    m,
                    s,
                    r["percent"],
                    r["denominator"],
                )
            confusions.extend(
                dict(split=split, source_species=scope, **r) for r in pairs
            )
        br, _ = fb.summarize(
            {
                k: v[subset]
                for k, v in raw.items()
                if k in ["A", "B"] or k.startswith(("C_", "D_"))
            }
        )
        for r in br:
            row(
                "fixed-budget-retrieval",
                "recall_pct",
                r["method"],
                str(r["seed"]),
                r["recall_pct"],
                q,
            )
        for cat in ["all", *CATEGORIES]:
            eligible_groups = [r for r in once if cat == "all" or cat == r["category"]]
            category_coverage.append(
                dict(
                    source_species=scope,
                    category=cat,
                    groups=len(eligible_groups),
                    positive=sum(int(r["positive"]) for r in eligible_groups),
                    negative=sum(int(r["negative"]) for r in eligible_groups),
                )
            )

            for seed in SEEDS:
                rr = [
                    r
                    for r in gg
                    if int(r["seed"]) == seed and (cat == "all" or r["category"] == cat)
                ]
                for m in ("E2", "E5"):
                    row(
                        "within-region-overlap",
                        "auroc",
                        m,
                        str(seed),
                        mean(float(r[m]) for r in rr) if rr else "",
                        len(rr),
                        cat,
                    )
        counts = Counter()
        for r in scoped(conf):
            counts[r["source_category"], r["target_category"]] += int(r["count"])
        n = sum(counts.values())
        assert n == total("both_reliable")
        row(
            "annotation-consistency",
            "both_reliable_pct",
            "annotations",
            "",
            100 * n / total("mapped"),
            total("mapped"),
        )
        for distance in range(5):
            num = sum(
                counts[a, b]
                for i, a in enumerate(CATEGORIES)
                for j, b in enumerate(CATEGORIES)
                if DISTANCES[i][j] == distance
            )
            row(
                "annotation-consistency",
                f"distance_{distance}",
                "annotations",
                "",
                100 * num / n,
                n,
            )
        wrong = sum(v for (a, b), v in counts.items() if a != b)
        for i, a in enumerate(CATEGORIES):
            for j in range(i + 1, len(CATEGORIES)):
                b = CATEGORIES[j]
                ab = counts[a, b]
                ba = counts[b, a]
                mismatches.append(
                    dict(
                        split=split,
                        source_species=scope,
                        category_a=a,
                        category_b=b,
                        distance=DISTANCES[i][j],
                        a_to_b=ab,
                        b_to_a=ba,
                        total=ab + ba,
                        percent_of_mismatches=100 * (ab + ba) / wrong if wrong else "",
                    )
                )
    write_csv(path / "coverage-summary.csv", coverage)
    write_csv(path / "overlap-category-coverage.csv", category_coverage)
    write_csv(path / "per-seed.csv", rows)
    write_csv(path / "confusions-per-seed.csv", confusions)
    write_csv(
        path / "consistency-mismatches.csv",
        sorted(mismatches, key=lambda r: (r["source_species"], -r["total"])),
    )
    means = []
    for (sp, m, a, b), rs in groups(
        confusions, ["source_species", "model", "true_category", "predicted_category"]
    ).items():
        vals = [r["percent"] for r in rs]
        means.append(
            dict(
                source_species=sp,
                model=m,
                true_category=a,
                predicted_category=b,
                mean_count=mean(r["count"] for r in rs),
                mean_percent=mean(vals),
                sample_sd=stdev(vals) if len(vals) > 1 else "",
            )
        )
    write_csv(
        path / "confusions-ranked.csv",
        sorted(
            means,
            key=lambda r: (
                r["source_species"],
                r["model"],
                -r["mean_count"],
                r["true_category"],
                r["predicted_category"],
            ),
        ),
    )
    return rows


KEYS = ["split", "source_species", "protocol", "metric", "category"]


def paired(rows):
    contrasts = []
    for key, rs in groups(rows, KEYS).items():
        by = {(r["model"], r["seed"]): r for r in rs}
        pairs = [
            ("E5", "E2"),
            ("E5", "DINO"),
            ("E2", "DINO"),
            (wr.HYBRID, "DINO"),
            (wr.HYBRID, "E5"),
            ("B", "A"),
            ("C", "A"),
            ("C", "B"),
            ("D", "A"),
            ("D", "B"),
        ]
        for a, b in pairs:
            for (m, s), r in by.items():
                if m != a:
                    continue
                ref = by.get((b, s), by.get((b, "")))
                if ref is None:
                    continue
                val = (
                    r["value"] - ref["value"]
                    if r["value"] != "" and ref["value"] != ""
                    else ""
                )
                contrasts.append(
                    dict(zip(KEYS, key), model=a + " minus " + b, seed=s, value=val)
                )
    return contrasts


def summary(rows):
    output = []
    for key, rs in groups(rows, [*KEYS, "model"]).items():
        v = [r["value"] for r in rs if r["value"] != ""]
        output.append(
            dict(
                zip([*KEYS, "model"], key),
                runs=len(v),
                mean=mean(v) if v else "",
                sample_sd=stdev(v) if len(v) > 1 else "",
            )
        )
    return output


def main():
    rows = report("validation") + report("test")
    diffs = paired(rows)
    write_csv(OUT / "paired-per-seed.csv", diffs)
    means = summary(rows)
    ds = summary(diffs)
    write_csv(OUT / "summary.csv", means)
    write_csv(OUT / "paired-summary.csv", ds)
    comparison = []
    for key, rs in groups(
        [r for r in means + ds if r["source_species"] == "all"],
        ["protocol", "metric", "category", "model"],
    ).items():
        vals = {r["split"]: r for r in rs}
        a, b = vals["validation"], vals["test"]
        comparison.append(
            dict(
                zip(["protocol", "metric", "category", "model"], key),
                validation=a["mean"],
                validation_sd=a["sample_sd"],
                test=b["mean"],
                test_sd=b["sample_sd"],
                test_minus_validation=(
                    b["mean"] - a["mean"] if a["mean"] != "" and b["mean"] != "" else ""
                ),
            )
        )
    write_csv(OUT / "validation-vs-test.csv", comparison)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained", sharey=True)
    colors = ["#555d63", "#266b9d", "#ac4c17"]
    for ax, metric, title in zip(
        axes,
        ["accuracy_pct", "within_recall_10"],
        ["Anatomical retrieval accuracy", "Within-region Recall@10%"],
    ):
        for idx, (model, color) in enumerate(zip(["DINO", "E2", "E5"], colors)):
            r = next(
                r for r in comparison if r["metric"] == metric and r["model"] == model
            )
            x = np.arange(2) + (idx - 1) * 0.24
            bars = ax.bar(
                x, [r["validation"], r["test"]], width=0.22, color=color, label=model
            )
            if model != "DINO":
                ax.errorbar(
                    x,
                    [r["validation"], r["test"]],
                    yerr=[r["validation_sd"], r["test_sd"]],
                    fmt="none",
                    ecolor="black",
                    capsize=3,
                    linewidth=1,
                )
        ax.set(
            title=title,
            xticks=[0, 1],
            xticklabels=["Validation", "Official test"],
            ylim=(0, 100),
        )
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Percent")
    axes[0].legend(frameon=False, loc="upper left", ncol=3, fontsize=8)
    fig.savefig(OUT / "descriptor-comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
