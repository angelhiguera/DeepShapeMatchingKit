"""Validate all original test packets and freeze independent test-only supervision."""

from collections import Counter
import base64
import html
import io
from pathlib import Path
import sys
import shutil

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from prepare import (
    LOCAL,
    OUT,
    ROOT,
    SHAPES,
    V1,
    V2,
    digest,
    inputs,
    loader_pairs,
    read,
    write,
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V1))
from validate_anatomy import validate_files
from render_multiview import select_views
from review import inspection
from export_annotation import verify_order
from scripts.semantic_overlap.prepare_anatomical_subset import vertex_labels
from scripts.semantic_overlap.anatomy import CATEGORIES, EDGES, DISTANCES


def gallery_image(path):
    with Image.open(path) as original:
        image = original.convert("RGB")
        image.thumbnail((1050, 410), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        image.save(encoded, format="WEBP", quality=84)
    data = base64.b64encode(encoded.getvalue()).decode("ascii")
    return f'<img src="data:image/webp;base64,{data}" alt="{html.escape(path.stem)}">'


def anatomy_sheet(base, meta, rows):
    palette = dict(
        zip(
            CATEGORIES,
            [
                (31, 119, 180),
                (255, 127, 14),
                (44, 160, 44),
                (214, 39, 40),
                (148, 103, 189),
                (140, 86, 75),
                (227, 119, 194),
            ],
        )
    )
    colors = {r["partfield_id"]: r for r in rows}
    tile = 360
    views = meta["selection"]["views"]
    sheet = Image.new("RGB", (tile * len(views), tile + 25), "white")
    for col, view in enumerate(views):
        fname = f"view_{view:02d}.png"
        mask = np.asarray(Image.open(base / "render/region_ids" / fname))
        rgb = np.asarray(Image.open(base / "render/rgb" / fname).convert("RGB"))
        shade = 0.55 + 0.45 * rgb.max(axis=2) / 255.0
        out = np.full_like(rgb, 255)
        yy, xx = np.indices(mask.shape)
        for reg in meta["regions"]:
            row = colors[reg["partfield_id"]]
            hit = mask == reg["mask_value"]
            out[hit] = shade[hit, None] * palette.get(row["primary"], (128, 128, 128))
            if row["relation"] != "single_category":
                out[hit & ((xx + yy) % 16 < 3)] = 35
        sheet.paste(
            Image.fromarray(out).resize((tile, tile), Image.Resampling.LANCZOS),
            (col * tile, 25),
        )
        ImageDraw.Draw(sheet).text((col * tile + 8, 6), f"Camera {view}", fill="black")
    path = base / "anatomy.png"
    sheet.save(path)
    return gallery_image(path)


def gallery(name, packet, rows, meta):
    base = packet.parent
    sheet = base / "inspection.jpg"
    inspection(base, sheet)
    native_image = base64.b64encode(sheet.read_bytes()).decode("ascii")
    header = (
        f'<h2>Independent inspection sheet</h2><p>An asterisk marks a context-only camera.</p><img src="data:image/jpeg;base64,{native_image}" alt="Original inspection sheet">'
        "<h2>Region decisions</h2><p>Blue head · orange neck · green torso · red hindquarters · purple foreleg · brown hind leg · pink tail. Stripes identify composition, uncertainty or unknown. Confidence and camera citations appear below.</p>"
        + anatomy_sheet(base, meta, rows)
    )

    items = []
    for row in rows:
        rid = row["partfield_id"]
        path = packet / f"region_{rid}.png"
        caption = f"{row['relation']} · {row['primary'] or '—'}"
        info = f"Secondary {row['secondary']} · Alternatives {row['alternatives']} · {row['confidence']} confidence · Cameras {row['views']}"
        items.append(
            f'<details><summary>Region {rid} · {html.escape(caption)}</summary><p>{html.escape(info)}</p><p>{html.escape(row["justification"])}</p>'
            + (
                gallery_image(path)
                if path.exists()
                else "<p>No highlight available.</p>"
            )
            + "</details>"
        )
    page = '<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1080px;margin:2em auto}img{max-width:100%}summary{cursor:pointer;padding:.5em}</style>'
    (OUT / "review" / f"{name}.html").write_text(
        page
        + f'<a href="index.html">All official test meshes</a><h1>{name}</h1>'
        + header
        + "".join(items)
    )


def freeze():
    manifest = inputs()
    assert manifest["meshes"] == read(OUT / "manifest.json")["meshes"]
    assert read(OUT / "manifest.json")["batches"] == manifest["batches"]
    assert {p.stem for p in (OUT / "annotations").glob("*.json")} == set(
        manifest["meshes"]
    )
    prior = read(V1 / "provenance.json")
    (OUT / "vertices").mkdir(exist_ok=True)
    (OUT / "review").mkdir(exist_ok=True)
    coverage = {}
    species = {}
    part_batches = []
    for i, names in enumerate(manifest["batches"], 1):
        batch = LOCAL / f"batch-{i:02}"
        receipt = read(batch / "partfield/batch.json")
        assert receipt["provenance"] == prior["partfield"] and receipt[
            "manifest_sha256"
        ] == digest(batch / "manifest.json")
        part_batches.append(receipt["manifest_sha256"])
        for name in names:
            spec = manifest["meshes"][name]
            base = batch / "local" / name
            bundle = batch / "partfield/bundles" / name
            packet = base / "packet"
            meta_path = base / "render/metadata.json"
            meta = read(meta_path)
            annotation = OUT / "annotations" / (name + ".json")
            ann = read(annotation)
            record = read(bundle / "partfield.json")
            assert record["provenance"] == prior["partfield"]
            assert all(digest(bundle / k) == h for k, h in record["files"].items())
            assert digest(bundle / (name + ".off")) == spec["off_sha256"]
            assert (
                digest(bundle / "mesh.ply") == meta["mesh_sha256"]
                and digest(bundle / "faces.npy") == meta["labels_sha256"]
            )
            pinfo = read(packet / "packet.json")
            template = (
                ROOT / "scripts/semantic_overlap/annotation_prompt.md"
            ).read_text()
            region_ids = [r["partfield_id"] for r in meta["selection"]["regions"]]
            expected = (
                template.split("## Caller provenance")[0]
                + f"\nRequired PartField IDs: {region_ids}\n"
            )
            assert (packet / "prompt.txt").read_text() == expected
            assert read(base / "packet.receipt.json")["inputs"]["prompt"] == digest(
                ROOT / "scripts/semantic_overlap/annotation_prompt.md"
            )
            checks = validate_files(
                name,
                annotation,
                meta_path,
                packet,
                OUT / "validation" / (name + ".json"),
            )
            source = trimesh.load(SHAPES / (name + ".off"), process=False)
            ply = trimesh.load(bundle / "mesh.ply", process=False)
            geometry = verify_order(source, ply)
            assert (geometry["vertices"], geometry["faces"]) == (
                spec["vertices"],
                spec["faces"],
            )
            labels = np.load(bundle / "faces.npy", allow_pickle=False)
            assert (
                labels.shape == (len(ply.faces),)
                and labels.dtype.kind in "iu"
                and len(np.unique(labels)) == 8
            )
            ids, cats = vertex_labels(
                ply, labels, ann["regions"], meta["selection"]["regions"]
            )
            archive = OUT / "vertices" / (name + ".npz")
            if not archive.exists():
                np.savez_compressed(
                    archive,
                    vertex_partfield_ids=ids,
                    anatomical_ids=cats,
                    face_partfield_ids=labels,
                )
            with np.load(archive, allow_pickle=False) as data:
                for key, expected in [
                    ("anatomical_ids", cats),
                    ("vertex_partfield_ids", ids),
                    ("face_partfield_ids", labels),
                ]:
                    np.testing.assert_array_equal(data[key], expected)
            counts = {cat: int(np.sum(cats == j)) for j, cat in enumerate(CATEGORIES)}
            entry = species.setdefault(spec["species"], Counter())
            entry.update(counts)
            entry.update(meshes=1, vertices=len(ids), eligible=int((cats >= 0).sum()))
            coverage[name] = dict(
                vertices=len(ids),
                eligible=sum(counts.values()),
                categories=counts,
                off_sha256=spec["off_sha256"],
                archive_sha256=digest(archive),
                annotation_sha256=checks["annotation_sha256"],
                metadata_sha256=digest(meta_path),
                packet_sha256=checks["packet_sha256"],
                face_labels_sha256=meta["labels_sha256"],
            )
            evidence = {
                r["partfield_id"]: [im["view"] for im in r["images"] if im["qualified"]]
                for r in meta["selection"]["regions"]
            }
            write(
                OUT / "evidence" / (name + ".json"),
                dict(
                    selection=meta["selection"],
                    hashes=pinfo["hashes"],
                    geometry=geometry,
                    qualifying_cameras=evidence,
                    packet_sha256=checks["packet_sha256"],
                ),
            )
            counts_by_camera = np.asarray(
                [v["visible_pixels"] for v in meta["views"]]
            ).T
            selection = meta["selection"]
            assert (
                selection["max_views"],
                selection["min_pixels"],
                selection["min_foreground_fraction"],
            ) == (3, 256, 0.05)
            selected, qualifies = select_views(counts_by_camera, 3, 256, 0.05)
            assert selected == selection["views"]
            for slot, ev in enumerate(selection["regions"]):
                assert [(im["view"], im["qualified"]) for im in ev["images"]] == [
                    (v, bool(qualifies[slot, v]))
                    for v in selected
                    if counts_by_camera[slot, v] > 0
                ]
            gallery(name, packet, ann["regions"], meta)
            for filename in ["metadata.json", "packet.json", "partfield.json"]:
                src = {
                    "metadata.json": meta_path,
                    "packet.json": packet / "packet.json",
                    "partfield.json": bundle / "partfield.json",
                }[filename]
                dst = OUT / "receipts" / name / filename
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            write(
                OUT / "receipts" / name / "review.json",
                dict(
                    inspection_sha256=digest(base / "inspection.jpg"),
                    gallery_sha256=digest(OUT / "review" / f"{name}.html"),
                    camera_selection_reproduced=True,
                ),
            )

    write(
        OUT / "vertices/official_test.json",
        dict(
            split="official_test",
            selection_sha256=digest(OUT / "manifest.json"),
            categories=CATEGORIES,
            edges=EDGES,
            distances=DISTANCES,
            meshes=coverage,
            pairs=loader_pairs(),
        ),
    )
    write(
        OUT / "coverage.json",
        dict(
            by_species=species,
            overall=sum(species.values(), Counter()),
            by_mesh=coverage,
        ),
    )
    write(
        OUT / "provenance.json",
        dict(
            manifest_sha256=digest(OUT / "manifest.json"),
            partfield=prior["partfield"],
            batch_manifest_hashes=part_batches,
            scripts=prior["scripts"],
            prompt=read(OUT / "prompt-provenance.json"),
        ),
    )
    (OUT / "review/index.html").write_text(
        '<!doctype html><meta charset="utf-8"><h1>Official test anatomical annotations</h1><p>Each partial was reviewed independently. Select a mesh to inspect its evidence and decisions.</p><ul>'
        + "".join(f'<li><a href="{n}.html">{n}</a></li>' for n in sorted(coverage))
        + "</ul>"
    )


if __name__ == "__main__":
    freeze()
