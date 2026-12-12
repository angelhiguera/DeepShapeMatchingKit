"""Offline batch inference on previously staged annotation packets."""
import argparse
import fcntl
import json
import os
import platform
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

from annotate_regions import write_new
from export_annotation import digest, validated_labels
from vlm_packets import read_packet


class HuggingFaceVLM:
    def __init__(self, cfg):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        options = dict(revision=cfg["revision"], local_files_only=True)
        if not torch.cuda.is_bf16_supported() or "A40" not in torch.cuda.get_device_name():
            raise RuntimeError("Pinned pilot requires one BF16-capable NVIDIA A40")
        versions = {pkg: version(pkg) for pkg in ("torch", "torchvision", "transformers")}
        if any(value != cfg[key] for key, value in versions.items()) or platform.python_version() != cfg["python"]:
            raise RuntimeError(f"Unexpected environment: {versions}, Python {platform.python_version()}")
        snapshot = snapshot_download(cfg["model"], **options)
        self.processor = AutoProcessor.from_pretrained(snapshot, use_fast=True, **options)
        self.model = AutoModelForImageTextToText.from_pretrained(
            snapshot, dtype=getattr(torch, cfg["precision"]), attn_implementation=cfg["attention"],
            **options).to("cuda").eval()
        self.generation = cfg["generation"]
        torch.cuda.synchronize()
        self.info = dict(packages=versions, python=platform.python_version(), cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name(), processor=self.processor.image_processor.to_dict(),
                         tokenizer=type(self.processor.tokenizer).__name__,
                         generation_defaults=self.model.generation_config.to_dict())

    def predict(self, prompt, images):
        from PIL import Image
        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        content = [{"type": "text", "text": prompt}]
        for path in images:
            with Image.open(path) as image:
                content.append({"type": "image", "image": image.convert("RGB")})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to("cuda")
        grid = inputs.image_grid_thw.tolist()
        patch = self.processor.image_processor.patch_size
        sizes = [dict(file=p.name, original_wh=item["image"].size, processed_wh=[w*patch, h*patch])
                 for p, item, (_, h, w) in zip(images, content[1:], grid, strict=True)]
        with torch.inference_mode():
            output = self.model.generate(**inputs, **self.generation)
        generated = output[:, inputs.input_ids.shape[1]:]
        raw = self.processor.batch_decode(generated, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)[0]
        return raw, dict(images=sizes, input_tokens=inputs.input_ids.shape[1],
                         output_tokens=generated.shape[1], peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved())


def validate(raw, meta, packet, checksum, cfg, diagnostic):
    diagnostic["invalid_json"] = True
    prediction = json.loads(raw)
    diagnostic["invalid_json"] = False
    rows = prediction["regions"]
    expected = [r["partfield_id"] for r in meta["regions"]]
    ids = [row.get("partfield_id") if isinstance(row, dict) else None for row in rows]
    counts = Counter(i for i in ids if type(i) is int)
    diagnostic.update(missing_ids=sorted(set(expected)-counts.keys()),
                      unexpected_ids=sorted(counts.keys()-set(expected)),
                      duplicate_ids=sorted(i for i,n in counts.items() if n > 1),
                      malformed_ids=sum(type(i) is not int for i in ids))
    if diagnostic["malformed_ids"]:
        raise ValueError("Invalid region ID type")
    for row in rows:
        if not isinstance(row["views"], list) or any(type(v) is not int for v in row["views"]):
            raise ValueError("Expected integer view IDs")
        if row["status"] == "named" and (not isinstance(row["label"], str) or
                                         row["label"] != row["label"].strip().lower()):
            raise ValueError("Expected lowercase label")
    validated_labels(prediction, meta, expected)
    for evidence in meta["selection"]["regions"]:
        row = next(r for r in rows if r["partfield_id"] == evidence["partfield_id"])
        if not any(im["qualified"] for im in evidence["images"]) and row["status"] != "insufficient_visibility":
            raise ValueError("Unqualified region requires insufficient_visibility")
    return dict(regions=rows, metadata_sha256=packet["metadata_sha256"], packet_sha256=checksum,
                prompt_version="partialsmal-v1/" + packet["hashes"]["prompt.txt"],
                annotator=cfg["model"] + "@" + cfg["revision"],
                segmentation_version="PartField K=8, face labels SHA-256 " + meta["labels_sha256"])


def run(args, backend=HuggingFaceVLM):
    start = time.monotonic()
    cfg = json.loads(args.config.read_text())
    index = json.loads((args.inputs / "index.json").read_text())
    names = [args.mesh] if args.mesh else sorted(index)
    signature = dict(config=cfg, packets=index, runner=digest(Path(__file__)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output / "run.json"
        if not manifest.exists():
            write_new(manifest, signature)
        if json.loads(manifest.read_text()) != signature:
            raise ValueError("Resume configuration differs")
        model = None
        for name in names:
            src = args.inputs / name
            packet, meta = read_packet(src, index[name])
            dest = args.output / name
            dest.mkdir(exist_ok=True)
            if (dest / "completed.json").exists():
                continue
            if model is None:
                load = time.monotonic()
                model = backend(cfg)
                session = Path(mkdtemp(prefix="session-", dir=args.output))
                write_new(session / "runtime.json", dict(**model.info, load_seconds=time.monotonic()-load,
                                                         slurm_job=os.getenv("SLURM_JOB_ID")))
            attempt = Path(mkdtemp(prefix="attempt-", dir=dest))
            began = time.monotonic()
            raw, stats = model.predict((src / "prompt.txt").read_text(), [src / n for n in packet["images"]])
            (attempt / "raw.txt").write_text(raw)
            diagnostic = {}
            try:
                prediction = validate(raw, meta, packet, index[name], cfg, diagnostic)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                diagnostic["error"] = str(exc)
            else:
                write_new(attempt / "validated.json", prediction)
            write_new(attempt / "result.json", dict(**stats, **diagnostic, seconds=time.monotonic()-began,
                                                    session=session.name, attempt=attempt.name))
            (dest / "completed.json").hardlink_to(attempt / "result.json")
        if model is not None:
            write_new(session / "elapsed.json", dict(seconds=time.monotonic()-start))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "config", "output"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--mesh")
    run(p.parse_args())
