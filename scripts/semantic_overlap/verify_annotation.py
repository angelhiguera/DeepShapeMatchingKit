"""One-mesh integration check using a temporary identity pair and the production loader."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import trimesh

from datasets.semantic_partialsmal_dataset import SemanticPartialSMALDataset
from losses.groupwise_rnc import groupwise_rnc_loss
from export_annotation import digest, vertex_regions, verify_order


def verify(off, archive, ply, face_labels):
    mesh = trimesh.load(off, process=False)
    verify_order(mesh, trimesh.load(ply, process=False))
    raw = np.load(face_labels, allow_pickle=False)
    region_keys, winners = vertex_regions(mesh, raw)
    with np.load(archive, allow_pickle=False) as data:
        info = json.loads(data["provenance"].item())
        assert digest(off) == info["off_sha256"]
        assert digest(ply) == info["render"]["mesh_sha256"]
        assert digest(face_labels) == info["render"]["labels_sha256"]
        np.testing.assert_array_equal(raw, data["face_partfield_ids"])
        np.testing.assert_array_equal(region_keys, data["partfield_ids"])
        expected_raw = np.full(len(winners), -1, dtype=np.int64)
        expected_raw[winners >= 0] = region_keys[winners[winners >= 0]]
        np.testing.assert_array_equal(expected_raw, data["vertex_partfield_ids"])
        labels = {row["partfield_id"]: row["label"] for row in info["annotation"]["regions"]}
        named = np.array([labels[r] is not None for r in region_keys])
        winners[~named[winners]] = -1
        np.testing.assert_array_equal(winners, data["region_ids"])
        emb = data["text_embeddings"]
        assert emb.dtype == np.float32 and len(emb) == len(region_keys)
        np.testing.assert_allclose(np.linalg.norm(emb, axis=1), named.astype(float), atol=1e-5)
        for i, rid in enumerate(region_keys):
            for j in range(i):
                if labels[rid] == labels[region_keys[j]]:
                    np.testing.assert_allclose(emb[i], emb[j], atol=1e-6)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "shapes").mkdir()
        (root / "maps").mkdir()
        (root / "shapes" / off.name).symlink_to(off.resolve())
        np.savetxt(root / "maps" / f"{off.stem}_{off.stem}.vts", np.arange(len(winners)), fmt="%d")
        dataset = SemanticPartialSMALDataset(str(root), archive.parent, return_corr=True, return_evecs=False)
        assert len(dataset) == 1
        pair = dataset[0]
        for shape in pair.values():
            np.testing.assert_array_equal(shape["verts"].numpy(), mesh.vertices.astype(np.float32))
            np.testing.assert_array_equal(shape["faces"].numpy(), mesh.faces)
            np.testing.assert_array_equal(shape["region_ids"].numpy(), winners)
            np.testing.assert_array_equal(shape["text_embeddings"].numpy(), emb)
        a, b = pair["first"], pair["second"]
        generator = torch.Generator().manual_seed(1234)
        x, y = [torch.randn(len(winners), 16, generator=generator, requires_grad=True) for _ in range(2)]
        loss = groupwise_rnc_loss(x, y, a["region_ids"], b["region_ids"],
                                  a["text_embeddings"], b["text_embeddings"])
        loss.backward()
        assert torch.isfinite(loss) and all(t.grad.isfinite().all() and t.grad.norm() > 0 for t in (x, y))
        print(f"RnC {loss.item():.6f}, gradient norms {x.grad.norm():.6f}, {y.grad.norm():.6f}")
    print("PartField IDs", region_keys.tolist())
    print("Vertex counts", [(winners == i).sum().item() for i in range(len(emb))])
    print("Embedding shape", emb.shape, emb.dtype)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("off", "archive", "ply", "labels"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    verify(args.off, args.archive, args.ply, args.labels)
