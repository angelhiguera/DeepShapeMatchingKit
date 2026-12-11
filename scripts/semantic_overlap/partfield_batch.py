"""Run the installed PartField mesh demo on a manifest and publish small verified bundles."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import trimesh

from export_annotation import verify_order


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def load(path):
    return trimesh.load(str(path), process=False)


def feature_ok(folder, name, original):
    try:
        verify_order(original, load(folder / f"input_{name}_0.ply"))
        features = np.load(folder / f"part_feat_{name}_0_batch.npy", mmap_mode="r")
        return features.shape == (len(original.faces), 448) and np.isfinite(features).all()
    except (ValueError, OSError, EOFError):
        return False


def convert(original, dest):
    # Plain indexed triangles avoid OBJ material or normal-induced vertex splits.
    with dest.open("w") as f:
        np.savetxt(f, original.vertices, fmt="v %.17g %.17g %.17g")
        np.savetxt(f, original.faces + 1, fmt="f %d %d %d")
    m = load(dest)
    np.testing.assert_array_equal(original.faces, m.faces)
    np.testing.assert_allclose(original.vertices, m.vertices, atol=1e-12, rtol=0)


def run(args):
    import torch
    root, repo = args.work.resolve(), args.partfield.resolve()
    manifest = json.loads(args.manifest.read_text())
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = repo / "model/model_objaverse.ckpt"
    config = repo / "configs/final/demo.yaml"
    git = lambda *cmd: subprocess.check_output(["git", "-C", repo, *cmd]).decode().strip()
    provenance = dict(commit=git("rev-parse", "HEAD"), tracked_diff_sha256=hashlib.sha256(
        subprocess.check_output(["git", "-C", repo, "diff", "HEAD"])).hexdigest(),
        checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), config_sha256=sha(config),
        torch=str(torch.__version__), python=platform.python_version(), numpy=np.__version__,
        gpu=torch.cuda.get_device_name(), level=8, max_levels=12, adjacency_option=0, preprocess_mesh=False)
    identity = dict(provenance=provenance, manifest_sha256=sha(args.manifest))
    stamp = root / "batch.json"
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        raise ValueError("Inputs or environment changed; choose a fresh work directory")
    if not stamp.exists():
        write_json(stamp, identity)
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    source = attempt / "obj"
    source.mkdir()
    output = attempt / "exp_results" / "features"
    output.mkdir(parents=True)
    feature_dirs = {}
    bundles = root / "bundles"
    bundles.mkdir(exist_ok=True)
    def event(stage, began, **info):
        with (root / "events.jsonl").open("a") as f:
            print(json.dumps(dict(stage=stage, seconds=time.monotonic()-began, **info)), file=f)
    meshes = {}
    for name in manifest["selected"]:
        started = time.monotonic()
        off = args.train / "shapes" / (name+".off")
        if sha(off) != manifest["meshes"][name]["off_sha256"]:
            raise ValueError(f"{name}: Marvin OFF differs from manifest")
        if name == "cuts_0_cow_02" and args.reuse_cow:
            if sha(off) != "5e220d548ec2c75b0731bcb4a69c6c2a184e72ccabff04473c80efc10941942b":
                raise ValueError("Wrong cow for reviewed annotation")
            event("reuse_local_cow", started, name=name)
            continue
        dest = bundles / name
        if dest.exists():
            receipt = json.loads((dest / "partfield.json").read_text())
            if receipt["provenance"] != provenance or not all(sha(dest / k)==v for k,v in receipt["files"].items()):
                raise ValueError(f"{dest}: published bundle changed")
            continue
        mesh = load(off)
        meshes[name] = (mesh, off)
        candidates = [root / "features", *sorted(root.glob("attempt-*/exp_results/features"))]
        cached = next((path for path in candidates if feature_ok(path, name, mesh)), None)
        feature_dirs[name] = cached or output
        if cached is None:
            convert(mesh, source / (name+".obj"))
            event("convert", started, name=name)
    if any(source.glob("*.obj")):
        started = time.monotonic()
        cmd = [sys.executable, "-u", str(repo/"partfield_inference.py"), "-c", str(config), "--opts",
               "continue_ckpt", str(checkpoint), "result_name", "features",
               "dataset.data_path", str(source), "preprocess_mesh", "False"]
        result = subprocess.run(cmd, cwd=attempt)
        event("inference", started, args=cmd, returncode=result.returncode)
    failures = []
    for name, (mesh, off) in meshes.items():
        started = time.monotonic()
        try:
            features = feature_dirs[name]
            if not feature_ok(features, name, mesh):
                raise ValueError("Missing or invalid PartField PLY/features")
            src = attempt / name
            src.mkdir()
            convert(mesh, src / (name+".obj"))
            cluster = root / "hierarchies" / name
            labels = cluster / "cluster_out" / f"{name}_0_08.npy"
            # Fresh output prevents the upstream script skipping partially clustered shapes.
            cluster.mkdir(parents=True, exist_ok=True)
            generated = Path(tempfile.mkdtemp(dir=cluster))
            subprocess.run([sys.executable, repo/"run_part_clustering.py", "--root", features,
                            "--dump_dir", generated, "--source_dir", src, "--use_agglo", "True",
                            "--max_num_clusters", "12", "--option", "0"], cwd=attempt, check=True)
            labels = generated / "cluster_out" / labels.name
            for level in range(1, 13):
                arr = np.load(labels.with_name(f"{name}_0_{level:02d}.npy"), allow_pickle=False)
                if (arr.shape != (len(mesh.faces),) or arr.dtype.kind not in "iu" or len(np.unique(arr)) != level):
                    raise ValueError(f"Invalid hierarchy level {level}")
            stage = Path(tempfile.mkdtemp(dir=attempt))
            for path, target in [(off, name+".off"), (features/f"input_{name}_0.ply", "mesh.ply"), (labels, "faces.npy")]:
                shutil.copyfile(path, stage / target)
            write_json(stage/"partfield.json", dict(name=name, provenance=provenance,
                       geometry=dict(vertices=len(mesh.vertices), faces=len(mesh.faces), ordered=True),
                       files={p.name:sha(p) for p in stage.iterdir()}))
            stage.rename(bundles / name)
            event("cluster_and_publish", started, name=name)
        except Exception as exc:
            failures.append(name)
            event("error", started, name=name, error=repr(exc))
    if failures:
        raise RuntimeError(f"See events.jsonl for {failures}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","train","partfield","manifest"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--reuse-cow", action="store_true")
    run(p.parse_args())
