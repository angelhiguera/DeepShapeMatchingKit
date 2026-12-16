"""Audit the published annotations using the original OFF files and offline galleries."""

from collections import Counter
import base64
import hashlib
from html.parser import HTMLParser
import io
import re

import numpy as np
from PIL import Image
import trimesh

from prepare import OUT, SHAPES, digest, inputs, loader_pairs, read, write


class Gallery(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
        self.details = 0

    def handle_starttag(self, tag, attrs):
        if tag == "details":
            self.details += 1
        if tag == "img":
            uri = dict(attrs)["src"]
            assert uri.startswith("data:image/")
            data = base64.b64decode(uri.split(",", 1)[1], validate=True)
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
            self.images.append(hashlib.sha256(data).hexdigest())


def audit():
    manifest = inputs()
    loader = read(OUT / "vertices/official_test.json")
    assert loader["selection_sha256"] == digest(OUT / "manifest.json")
    assert manifest["source_sha256"] == read(OUT / "manifest.json")["source_sha256"]
    assert loader["pairs"] == loader_pairs()
    assert set(loader["meshes"]) == set(manifest["meshes"])
    totals = Counter()
    for name, spec in manifest["meshes"].items():
        info = loader["meshes"][name]
        receipt = OUT / "receipts" / name
        ann_path = OUT / "annotations" / (name + ".json")
        ann = read(ann_path)
        assert info["annotation_sha256"] == digest(ann_path)
        assert ann["metadata_sha256"] == digest(receipt / "metadata.json")
        assert ann["packet_sha256"] == digest(receipt / "packet.json")
        ap = OUT / "vertices" / (name + ".npz")
        assert digest(ap) == info["archive_sha256"]
        with np.load(ap, allow_pickle=False) as data:
            face, regions, ids = (
                data[k]
                for k in (
                    "face_partfield_ids",
                    "vertex_partfield_ids",
                    "anatomical_ids",
                )
            )
        source = trimesh.load(SHAPES / (name + ".off"), process=False)
        _, compact = np.unique(face, return_inverse=True)
        tri = source.vertices[source.faces]
        area2 = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        n = len(source.vertices)
        keys = np.repeat(compact, 3) + 8 * source.faces.ravel()
        votes = np.bincount(keys, weights=np.repeat(area2, 3), minlength=8 * n).reshape(
            n, 8
        )
        winners = np.unique(face)[votes.argmax(1)]
        winners[votes.max(1) == 0] = -1
        np.testing.assert_array_equal(winners, regions)
        expected = np.full(n, -1, dtype=np.int64)
        camera = read(receipt / "metadata.json")
        views = {v["view"]: v for v in camera["views"]}
        for row, ev in zip(ann["regions"], camera["selection"]["regions"], strict=True):
            rid = row["partfield_id"]
            slot = ev["region_id"]
            assert rid == ev["partfield_id"]
            cited = row["views"]
            present = {im["view"] for im in ev["images"]}
            assert set(cited) <= present
            qualified = []
            for im in ev["images"]:
                v = im["view"]
                counts = views[v]["visible_pixels"]
                good = counts[slot] >= 256 and counts[slot] * 20 >= sum(counts)
                assert good == im["qualified"]
                if good:
                    qualified.append(v)
            if row["primary"]:
                assert set(cited) & set(qualified)
            if (
                row["relation"] == "single_category"
                and row["confidence"] == "high"
                and set(cited) & set(qualified)
            ):
                expected[winners == rid] = loader["categories"].index(row["primary"])
            totals["regions"] += 1
        np.testing.assert_array_equal(expected, ids)
        assert info["eligible"] == int((ids >= 0).sum())
        page = OUT / "review" / f"{name}.html"
        g = Gallery()
        g.feed(page.read_text())
        review = read(receipt / "review.json")
        assert g.details == 8 and len(g.images) == 2 + sum(
            bool(r["images"]) for r in camera["selection"]["regions"]
        )
        assert (
            g.images[0] == review["inspection_sha256"]
            and digest(page) == review["gallery_sha256"]
        )
        assert read(OUT / "validation" / (name + ".json"))["valid"]
        totals.update(
            meshes=1,
            vertices=n,
            eligible_vertices=int((ids >= 0).sum()),
            faces=len(face),
        )
    assert totals["meshes"] == 89 and totals["regions"] == 712
    assert set(
        re.findall(r'href="([^"]+)\.html"', (OUT / "review/index.html").read_text())
    ) == set(manifest["meshes"])
    write(
        OUT / "verification.json",
        dict(
            **totals,
            pairs=len(manifest["pairs"]),
            all_checks_passed=True,
            checks=[
                "Original OFF hashes, face counts and area-weighted incident-face votes",
                "All per-vertex region and anatomical IDs reconstructed independently in OFF vertex order",
                "Evidence and record hashes, qualifying pixel counts and cited camera IDs",
                "Every review page linked, all embedded images decoded and inspection image hashes matched",
            ],
        ),
    )
    print(dict(totals))


if __name__ == "__main__":
    audit()
