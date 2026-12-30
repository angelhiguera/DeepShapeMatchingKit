"""Build an offline PartialSMAL viewer for one mesh or a comparison."""
import argparse
import base64
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
WOLF = "cuts_4_wolf_03"


def read_mesh(source, name):
    text = source.read_text(encoding="utf-8")
    match = re.search(r"""<script\b[^>]*\bid=["']payload["'][^>]*>(.*?)</script>""",
                      text, re.S | re.I)
    data = json.loads(match[1] if match else text)
    if "pairs" in data:
        meshes = [m for p in data["pairs"] for m in (p["meshes"] if isinstance(p, dict) else p)]
    else:
        meshes = [data]
    selected = next((m for m in meshes if m["name"] == name), None)
    if selected is None:
        raise ValueError(f"{name} missing. Available: {', '.join(m['name'] for m in meshes)}")
    mesh = {k: selected[k] for k in ("name", "xyz", "faces", "label")}
    xyz, faces, label = (base64.b64decode(mesh[key], validate=True)
                         for key in ("xyz", "faces", "label"))
    if not label or len(xyz) != 12 * len(label) or not faces or len(faces) % 6:
        raise ValueError("Expected float32 vertices, uint16 faces and int8 labels.")
    if "label_sided" in selected:
        sided = selected["label_sided"]
        if not isinstance(sided, list) or len(sided) != len(label) or not all(
                isinstance(s, str) for s in sided):
            raise ValueError("Expected one side-aware region name per vertex.")
        mesh["label_sided"] = sided
    return mesh


def bundle(mesh, target=None, precompute=False):
    html = (HERE / "index.html").read_text(encoding="utf-8")
    cache = None
    if precompute:
        if not target:
            raise ValueError("--precompute requires a target.")
        result = subprocess.run(["node", str(HERE / "precompute.cjs")],
                                text=True, input=json.dumps(target), stdout=subprocess.PIPE,
                                check=True)
        cache = json.loads(result.stdout)
    for name, data in [("meshData", mesh), ("targetData", target), ("fanCache", cache)]:
        payload = json.dumps(data, separators=(",", ":"), ensure_ascii=True).replace("<", r"\u003c")
        html = html.replace(f'id="{name}">null', f'id="{name}">' + payload)
    for filename in ("matching.js", "geometry.js", "comparison.js", "viewer.js"):
        script = (HERE / filename).read_text(encoding="utf-8")
        html = html.replace(f'<script src="{filename}"></script>', f"<script>\n{script}\n</script>")
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local HTML report or single mesh JSON")
    parser.add_argument("output", type=Path, help="New HTML file outside the repository")
    parser.add_argument("--mesh", default=WOLF)
    parser.add_argument("--target", type=Path, help="Local target report or single mesh JSON")
    parser.add_argument("--target-mesh", default="cuts_13_dog_07")
    parser.add_argument("--precompute", action="store_true", help="Cache default target fans with Node 18+")
    args = parser.parse_args()
    mesh = read_mesh(args.source, args.mesh)
    target = read_mesh(args.target, args.target_mesh) if args.target else None
    html = bundle(mesh, target, args.precompute)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(html)
    print(f"Saved {mesh['name']} to {args.output}")
