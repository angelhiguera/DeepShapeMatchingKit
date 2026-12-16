"""Check validation against the archived six diagnostics and test archive integrity."""

import hashlib
import json
import subprocess

import numpy as np

from evaluate import OUT, ROOT, TEST, SPLITS, STEP, SEEDS, CATEGORIES, DISTANCES, wr, fb
from report import csv_rows

COMMIT = "a9c124d4684de59bd6993e4b24f8da1758534ed7"


def same(x, y):
    np.testing.assert_allclose(float(x), float(y), atol=1e-10, rtol=0)


def verify():
    filename = TEST / "vertices/official_test.json"
    blob = subprocess.check_output(["git", "show", f"{COMMIT}:{filename}"])
    assert hashlib.sha256(blob).hexdigest() == SPLITS["test"][2]
    base = OUT / "validation"
    records = {
        (r["protocol"], r["metric"], r["category"], r["model"], r["seed"]): r
        for r in csv_rows(base / "per-seed.csv")
        if r["source_species"] == "all"
    }

    def value(p, k, m, s="", cat="all"):
        return records[p, k, cat, m, s]["value"]

    for r in csv_rows(ROOT / "anatomical-similarity/accuracy.csv"):
        if r["split"] == "validation" and int(r["updates"]) == STEP:
            same(
                value("anatomical-similarity", "accuracy_pct", r["model"], r["seed"]),
                100 * float(r["anatomical_retrieval_accuracy"]),
            )
    with np.load(base / "query-outcomes.npz") as ours, np.load(
        wr.OUT / "query-outcomes.npz"
    ) as old, np.load(fb.OUT / "query-outcomes.npz") as budget:
        for k in ["direction_names", "offsets", "source_vertex", "target_vertex"]:
            np.testing.assert_array_equal(ours[k], old[k])
            np.testing.assert_array_equal(ours[k], budget[k])
        np.testing.assert_array_equal(ours["DINO"], old["DINO"])
        for m in ["E2", "E5"]:
            for s in SEEDS:
                np.testing.assert_array_equal(ours[f"{m}_{s}"], old[f"{m}_{s}_{STEP}"])
        for k in ["A", "B"] + [f"{m}_{s}" for m in "CD" for s in SEEDS]:
            np.testing.assert_array_equal(ours[k], budget[k])
        for s in SEEDS:
            np.testing.assert_array_equal(
                ours[f"guided_category_{s}"], budget[f"category_{s}"]
            )
            np.testing.assert_array_equal(
                ours[f"prediction_E5_{s}"] < 0, budget[f"tie_{s}"]
            )
    for r in csv_rows(wr.OUT / "per-seed.csv"):
        if r["step"] in ("", str(STEP)):
            for k in wr.METRICS:
                if r[k]:
                    same(
                        value("within-region-retrieval", k, r["model"], r["seed"]), r[k]
                    )
    for r in csv_rows(ROOT / "region-error-severity/distances-per-seed.csv"):
        same(
            value(
                "region-error-severity",
                r["population"] + "_" + r["distance"],
                r["model"],
                r["seed"],
            ),
            r["percent"],
        )

    def key(r):
        return tuple(
            r[k] for k in ("model", "seed", "true_category", "predicted_category")
        )

    cc = {
        key(r): r
        for r in csv_rows(base / "confusions-per-seed.csv")
        if r["source_species"] == "all"
    }
    for r in csv_rows(ROOT / "region-error-severity/confusions-per-seed.csv"):
        assert cc[key(r)]["count"] == r["count"]

    def group(r):
        return tuple(r[k] for k in ("source", "target", "category", "seed"))

    old = {
        group(r): r for r in csv_rows(ROOT / "within-region-overlap/group-auroc.csv")
    }
    new = {group(r): r for r in csv_rows(base / "overlap-groups.csv")}
    assert old.keys() == new.keys()
    for k, r in old.items():
        for f in ("E2", "E5", "positive", "negative"):
            same(r[f], new[k][f])
    for r in csv_rows(ROOT / "annotation-consistency/distances.csv"):
        if r["split"] == "validation":
            same(
                value(
                    "annotation-consistency", "distance_" + r["distance"], "annotations"
                ),
                r["percent_of_both_reliable"],
            )
    old = next(
        r
        for r in csv_rows(ROOT / "annotation-consistency/coverage.csv")
        if r["split"] == "validation"
    )
    same(
        value("annotation-consistency", "both_reliable_pct", "annotations"),
        old["percent_of_mapped"],
    )
    mm = {
        (r["category_a"], r["category_b"]): r
        for r in csv_rows(base / "consistency-mismatches.csv")
        if r["source_species"] == "all"
    }
    for r in csv_rows(ROOT / "annotation-consistency/mismatches.csv"):
        if r["split"] == "validation":
            for field in ("a_to_b", "b_to_a"):
                assert r[field] == mm[r["category_a"], r["category_b"]][field]
    c = next(
        r
        for r in csv_rows(base / "coverage-summary.csv")
        if r["source_species"] == "all"
    )
    assert [
        int(c[k])
        for k in (
            "similarity_queries",
            "similarity_pairs",
            "retrieval_queries",
            "overlap_groups",
            "both_reliable",
        )
    ] == [9811, 6, 8480, 21, 5663]
    test_cov = next(
        r
        for r in csv_rows(OUT / "test/coverage-summary.csv")
        if r["source_species"] == "all"
    )
    assert [
        int(test_cov[k])
        for k in (
            "pairs",
            "directions",
            "source_meshes",
            "unique_reliable_vertices",
            "mapped",
        )
    ] == [50, 100, 89, 163190, 120931]
    with np.load(OUT / "test/query-outcomes.npz") as test:
        for off, (a, b) in enumerate(test["direction_names"]):
            sl = slice(*test["offsets"][off : off + 2])
            raw = np.loadtxt(SPLITS["test"][1] / "maps" / f"{a}_{b}.vts", dtype=int)
            with np.load(TEST / "vertices" / (b + ".npz")) as archive:
                ids = archive["anatomical_ids"]
            q = np.flatnonzero(raw >= 0)
            q = q[ids[raw[q]] >= 0] if len(set(ids[ids >= 0])) >= 2 else q[:0]
            np.testing.assert_array_equal(q, test["source_vertex"][sl])
            np.testing.assert_array_equal(raw[q], test["target_vertex"][sl])
            np.testing.assert_array_equal(ids[raw[q]], test["truth"][sl])
    receipt = dict(
        annotation_commit=COMMIT,
        annotation_manifest_sha256=SPLITS["test"][2],
        validation="All six endpoint reproductions passed",
        validation_mapped_queries=8480,
        validation_overlap_groups=21,
        test_aligned_mapped_queries=int(test_cov["retrieval_queries"]),
        test_eligible_overlap_groups=int(test_cov["overlap_groups"]),
        checks=[
            "Validation balanced accuracy by seed",
            "Exact validation identities, indices, region and within-region flags",
            "All validation fixed-budget hits, E5 category predictions and ties",
            "Validation graph distance bins and directed confusions",
            "All validation intra-region AUROCs and GT class counts",
            "Validation annotation distances, both-endpoint coverage and mismatches",
            "Test query identities rederived from raw maps and frozen anatomical IDs",
        ],
    )
    (OUT / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["validation"])


if __name__ == "__main__":
    verify()
