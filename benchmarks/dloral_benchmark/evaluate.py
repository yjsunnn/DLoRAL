#!/usr/bin/env python3
"""Evaluate saved video frames with explicit alignment and metric protocols."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FR = {"psnr", "ssim", "lpips", "dists"}
NR = {"brisque", "musiq", "clipiqa", "maniqa"}
SUPPORTED = FR | NR | {"dover"}
DEFAULT_METRICS = "psnr,ssim,lpips,dists,brisque,musiq,clipiqa,maniqa"


def natural_key(value):
    return tuple((1, int(x)) if x.isdigit() else (0, x.lower())
                 for x in re.split(r"(\d+)", str(value)))


def collect(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Frame root does not exist: {root}")
    found = {}
    for directory in sorted([root, *(p for p in root.rglob("*") if p.is_dir())],
                            key=lambda p: natural_key(p.relative_to(root))):
        frames = sorted((p for p in directory.iterdir()
                         if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                        key=lambda p: natural_key(p.name))
        if frames:
            found[directory.relative_to(root).as_posix()] = frames
    if not found:
        raise ValueError(f"No image sequences found under {root}")
    return found


def aligned_frames(result, gt, result_offset=0, gt_offset=0, policy="strict"):
    if result_offset < 0 or gt_offset < 0:
        raise ValueError("Frame offsets must be non-negative sorted-frame indices")
    r, g = result[result_offset:], gt[gt_offset:]
    if not r or not g:
        raise ValueError("Offset leaves an empty result or GT sequence")
    if policy == "strict" and len(r) != len(g):
        raise ValueError(f"Frame count mismatch after offsets: result={len(r)}, GT={len(g)}. "
                         "Check alignment or explicitly select frame_policy=truncate.")
    n = min(len(r), len(g))
    return r[:n], g[:n], {"result_total": len(result), "gt_total": len(gt),
                          "result_offset": result_offset, "gt_offset": gt_offset,
                          "paired_frames": n, "result_tail_dropped": len(r) - n,
                          "gt_tail_dropped": len(g) - n}


def build_plan(spec):
    result = collect(spec["result_dir"])
    if not spec.get("gt_dir"):
        return result, {}
    gt = collect(spec["gt_dir"])
    mode = spec.get("pair_mode", "name")
    mapping = spec.get("video_map")
    if mapping is not None:
        if set(mapping) != set(result) or len(set(mapping.values())) != len(mapping):
            raise ValueError("video_map must map every result video exactly once to unique GT videos")
    elif mode == "name":
        if set(result) != set(gt):
            raise ValueError(f"Video names differ; result-only={sorted(set(result) - set(gt))}, "
                             f"GT-only={sorted(set(gt) - set(result))}. Use video_map or pair_mode=order.")
        mapping = {name: name for name in result}
    elif mode == "order":
        if len(result) != len(gt):
            raise ValueError("pair_mode=order requires equal video counts")
        mapping = dict(zip(result, gt))
    else:
        raise ValueError(f"Unknown pair_mode: {mode}")
    paired = {}
    for name, gt_name in mapping.items():
        if gt_name not in gt:
            raise ValueError(f"Unknown GT video in video_map: {gt_name}")
        r, g, info = aligned_frames(
            result[name], gt[gt_name], spec.get("result_offset", 0),
            spec.get("gt_offset", 0), spec.get("frame_policy", "strict"))
        paired[name] = (r, g, dict(info, gt_video=gt_name))
    return result, paired


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False keeps reports interoperable: exact-image PSNR is encoded below.
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def encode_score(value):
    if math.isnan(value):
        raise ValueError("Metric returned NaN")
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def numeric(value):
    return float(value)


def aggregate(records):
    keys = sorted({key for row in records.values() for key in row})
    average, all_frames = {}, {}
    for key in keys:
        sequences = [row[key] for row in records.values() if key in row]
        # Mean frames within a video, then equal-weight mean over videos.
        average[key] = encode_score(statistics.mean(
            statistics.mean(map(numeric, values)) for values in sequences))
        all_frames[key] = encode_score(statistics.mean(
            numeric(value) for values in sequences for value in values))
    return average, all_frames


def checkpoint_metadata(path):
    if path is None:
        return None
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"declared_path": str(path), "sha256": digest.hexdigest(),
            "note": "User-declared inference checkpoint; not proof these frames were generated by it."}


def package_versions():
    versions = {"python": sys.version.split()[0]}
    for name in ("torch", "torchvision", "pyiqa", "Pillow", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def load_tensor(path, device):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as image:
        data = np.array(image.convert("RGB"), copy=True)
    return torch.from_numpy(data).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0


def prepare_fr(result, gt, spatial, border):
    import torch.nn.functional as F
    if result.shape[-2:] != gt.shape[-2:]:
        if spatial != "resize_result":
            raise ValueError(f"Spatial mismatch: result={result.shape[-2:]}, GT={gt.shape[-2:]}. "
                             "Explicitly select spatial=resize_result if justified.")
        result = F.interpolate(result, size=gt.shape[-2:], mode="bilinear",
                               align_corners=False).clamp(0, 1)
    if border:
        if 2 * border >= min(gt.shape[-2:]):
            raise ValueError("crop_border removes the entire image")
        result, gt = result[..., border:-border, border:-border], gt[..., border:-border, border:-border]
    return result, gt


class IQA:
    def __init__(self, names, device, color_space, shared=None):
        import pyiqa
        shared = {} if shared is None else shared
        self.metrics = {}
        self.settings = {}
        for name in sorted(names):
            kwargs = {"device": device}
            if name in {"psnr", "ssim"}:
                kwargs.update(test_y_channel=color_space == "y", color_space="ycbcr", crop_border=0)
            self.settings[name] = dict(kwargs)
            if name not in shared:
                shared[name] = pyiqa.create_metric(name, **kwargs).eval()
            self.metrics[name] = shared[name]

    def score(self, name, image, gt=None):
        import torch
        with torch.inference_mode():
            fn = self.metrics[name]
            value = fn(image, gt) if gt is not None else fn(image)
        value = float(value.item())
        if not math.isfinite(value) and not (name == "psnr" and value == math.inf):
            raise ValueError(f"{name} returned a nonfinite score: {value}")
        return encode_score(value)


def encode_lossless(frames, output, fps):
    from PIL import Image
    with Image.open(frames[0]) as image:
        width, height = image.size
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(output)]
    # Temporary stderr avoids a full pipe blocking the encoder.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        try:
            for frame in frames:
                with Image.open(frame) as image:
                    if image.size != (width, height):
                        raise ValueError(f"Variable-size video: {frame}")
                    process.stdin.write(image.convert("RGB").tobytes())
            process.stdin.close()
            if process.wait():
                errors.seek(0)
                raise RuntimeError(f"ffmpeg failed: {errors.read().decode(errors='replace')}")
        except BaseException:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.kill()
            process.wait()
            raise


def evaluate_dover(videos, output, args, fps):
    root = Path(args.dover_root).resolve()
    script = root / "evaluate_a_set_of_videos.py"
    if not script.is_file():
        raise ValueError(f"Missing official DOVER evaluator: {script}")
    if not shutil.which("ffmpeg"):
        raise ValueError("DOVER evaluation requires ffmpeg with libx264")
    # Flat, generated names avoid collisions between nested sequence names.
    with tempfile.TemporaryDirectory(prefix="dover-", dir=output) as temp:
        temp = Path(temp)
        names = {f"video_{i:06d}.mp4": name for i, name in enumerate(videos)}
        for filename, name in names.items():
            encode_lossless(videos[name], temp / filename, fps)
        scores = {name: [] for name in videos}
        for repeat in range(args.dover_repeats):
            csv_path = output / f"dover_{repeat + 1:02d}.csv"
            command = [args.dover_python, str(script), "-in", str(temp),
                       "-out", str(csv_path), "-d", args.device]
            if args.dover_opt:
                command.extend(["-o", str(Path(args.dover_opt).resolve())])
            with (output / f"dover_{repeat + 1:02d}.log").open("w") as log:
                csv_path.unlink(missing_ok=True)
                subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            seen = set()
            with csv_path.open(newline="") as stream:
                for row in csv.DictReader(stream, skipinitialspace=True):
                    filename = Path(row["path"].strip()).name
                    if filename not in names or filename in seen:
                        raise ValueError(f"Unexpected or duplicate DOVER video: {filename}")
                    seen.add(filename)
                    score = float(row["overall/final score"])
                    if not math.isfinite(score):
                        raise ValueError(f"Nonfinite DOVER score for {filename}")
                    scores[names[filename]].append(score)
            if seen != set(names):
                raise ValueError(f"DOVER skipped videos: {set(names) - seen}")
    # Each video stores each repetition; dataset mean is equal-weight over videos.
    return scores


def evaluate(spec, args, checkpoint, iqa_cache):
    output = Path(args.output_dir).resolve() / spec["name"]
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / ("validation.json" if args.dry_run else "metrics_results.json")
    if report_path.exists() and not args.overwrite:
        raise ValueError(f"Output exists: {report_path}; use --overwrite to replace it")
    if args.overwrite:
        report_path.unlink(missing_ok=True)
        if not args.dry_run:
            (output / "metrics_summary.csv").unlink(missing_ok=True)
    videos, paired = build_plan(spec)
    requested = set(args.metrics)
    active = requested if paired else requested - FR
    manifest = {}
    for name, frames in videos.items():
        item = {"result_frames": [str(p) for p in frames], "native_frame_count": len(frames)}
        if name in paired:
            r, g, info = paired[name]
            item.update(info, paired_result_frames=[str(p) for p in r], gt_frames=[str(p) for p in g])
        manifest[name] = item
    report = {
        "schema_version": 1, "dataset": spec["name"], "protocol": spec,
        "metrics_requested": sorted(requested), "metrics_active": sorted(active),
        "metrics_not_applicable": sorted(requested - active),
        "checkpoint": checkpoint, "versions": package_versions(), "seed": args.seed,
        "aggregation": "mean frames within video, then equal-weight mean over videos",
        "no_reference_scope": "all native result frames; independent of FR truncation/resize/crop",
        "psnr_ssim_color_space": args.color_space, "manifest": manifest,
    }
    if args.dry_run:
        # Structural and geometry validation without importing torch/pyiqa or fetching weights.
        validate_geometry(videos, paired, spec)
        atomic_json(report_path, report)
        print(f"[{spec['name']}] validated {len(videos)} videos -> {report_path}")
        return report
    if not active:
        raise ValueError(f"No applicable metrics for {spec['name']}")
    validate_geometry(videos, paired, spec)
    metric_names = active & (FR | NR)
    iqa_key = tuple(sorted(metric_names))
    if metric_names and iqa_key not in iqa_cache:
        iqa_cache[iqa_key] = IQA(metric_names, args.device, args.color_space,
                                iqa_cache.setdefault("shared", {}))
    iqa = iqa_cache.get(iqa_key)
    if iqa:
        report["pyiqa_constructor_options"] = iqa.settings
    records = {name: {} for name in videos}
    report["per_video"] = {}
    for name, frames in videos.items():
        row = records[name]
        if active & NR:
            for frame in frames:
                image = load_tensor(frame, args.device)
                for metric in sorted(active & NR):
                    row.setdefault(metric, []).append(iqa.score(metric, image))
        if active & FR:
            r, g, _ = paired[name]
            for rp, gp in zip(r, g):
                result, gt = prepare_fr(load_tensor(rp, args.device), load_tensor(gp, args.device),
                                        spec["spatial"], spec["crop_border"])
                for metric in sorted(active & FR):
                    row.setdefault(metric, []).append(iqa.score(metric, result, gt))
        report["per_video"][name] = {
            "per_frame": dict(row),
            "average": {m: encode_score(statistics.mean(map(numeric, vs))) for m, vs in row.items()},
        }
        print(f"[{spec['name']}] {name}: {report['per_video'][name]['average']}", flush=True)
    if "dover" in active:
        scores = evaluate_dover(videos, output, args, spec["fps"])
        for name, repeats in scores.items():
            records[name]["dover"] = repeats
            report["per_video"][name]["dover_repeats"] = repeats
            report["per_video"][name]["average"]["dover"] = statistics.mean(repeats)
        report["dover"] = {"encoding": "libx264 qp=0 yuv444p", "fps": spec["fps"],
                           "repeats": args.dover_repeats, "root": str(Path(args.dover_root).resolve()),
                           "opt": str(Path(args.dover_opt).resolve()) if args.dover_opt else None,
                           "python": args.dover_python,
                           "sampling": "official DOVER evaluator; external RNG is not controlled"}
    report["average"], report["all_sample_average"] = aggregate(records)
    atomic_json(report_path, report)
    write_summary(output / "metrics_summary.csv", [report])
    return report


def validate_geometry(videos, paired, spec):
    from PIL import Image
    for frames in videos.values():
        expected = None
        for frame in frames:
            with Image.open(frame) as image:
                size = image.size
            if expected is not None and size != expected:
                raise ValueError(f"Variable-size result sequence: {frame}")
            expected = size
    for r, g, _ in paired.values():
        for rp, gp in zip(r, g):
            with Image.open(rp) as image:
                rs = image.size
            with Image.open(gp) as image:
                gs = image.size
            if rs != gs and spec["spatial"] == "error":
                raise ValueError(f"Spatial mismatch: {rp} {rs} vs {gp} {gs}")
            if 2 * spec["crop_border"] >= min(gs):
                raise ValueError("crop_border removes the entire GT image")


def write_summary(path, reports):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["dataset", "metric", "value"])
            for report in reports:
                for metric, value in sorted(report.get("average", {}).items()):
                    writer.writerow([report["dataset"], metric, value])
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_specs(args):
    if args.config:
        config_path = Path(args.config).resolve()
        config = json.loads(config_path.read_text())
        specs = config["datasets"]
        base = config_path.parent
    else:
        specs = [{"name": args.dataset, "result_dir": args.result_dir, "gt_dir": args.gt_dir,
                  "gt_offset": args.gt_offset, "result_offset": args.result_offset,
                  "pair_mode": args.pair_mode, "frame_policy": args.frame_policy,
                  "spatial": args.spatial, "crop_border": args.crop_border, "fps": args.fps}]
        base = Path.cwd()
    if not isinstance(specs, list) or not specs:
        raise ValueError("Config must contain a non-empty datasets list")
    selected = []
    names = set()
    for raw in specs:
        spec = dict(raw)
        name = spec["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Invalid dataset name: {name}")
        if name in names:
            raise ValueError(f"Duplicate dataset name: {name}")
        names.add(name)
        for key in ("result_dir", "gt_dir"):
            if spec.get(key):
                path = Path(os.path.expandvars(spec[key])).expanduser()
                spec[key] = str((base / path).resolve())
        for key, default in (("gt_offset", 0), ("result_offset", 0), ("crop_border", 0)):
            spec.setdefault(key, default)
            if type(spec[key]) is not int or spec[key] < 0:
                raise ValueError(f"{key} must be a non-negative integer")
        for key, default, choices in (
            ("pair_mode", "name", {"name", "order"}),
            ("frame_policy", "strict", {"strict", "truncate"}),
            ("spatial", "error", {"error", "resize_result"}),
        ):
            spec.setdefault(key, default)
            if spec[key] not in choices:
                raise ValueError(f"Invalid {key}: {spec[key]}")
        spec.setdefault("fps", 24)
        if not isinstance(spec["fps"], (int, float)) or not math.isfinite(spec["fps"]) or spec["fps"] <= 0:
            raise ValueError("fps must be finite and positive")
        if name.lower() == "videolq" and spec.get("gt_dir"):
            raise ValueError("VideoLQ has no ground truth; do not use LQ as FR ground truth")
        selected.append(spec)
    return selected


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example: python evaluate.py --config datasets.example.json --output-dir evaluation. "
               "Config paths are relative to the JSON file. Scores average frames within each "
               "video, then videos equally. NR metrics use all native result frames. "
               "Paper E*warp is not implemented.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="JSON with datasets list; paths relative to JSON")
    source.add_argument("--result-dir", help="Root containing per-video image frame directories")
    parser.add_argument("--dataset", default="custom")
    parser.add_argument("--gt-dir")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gt-offset", type=int, default=0, help="GT leading frames to skip by sorted index")
    parser.add_argument("--result-offset", type=int, default=0)
    parser.add_argument("--pair-mode", choices=["name", "order"], default="name")
    parser.add_argument("--frame-policy", choices=["strict", "truncate"], default="strict",
                        help="After offsets: require equal counts, or explicitly drop unmatched tails")
    parser.add_argument("--spatial", choices=["error", "resize_result"], default="error",
                        help="FR only: reject size mismatch or bilinearly resize result to GT")
    parser.add_argument("--crop-border", type=int, default=0, help="FR-only border crop in GT pixels")
    parser.add_argument("--color-space", choices=["rgb", "y"], default="rgb",
                        help="PSNR/SSIM only; default: rgb; y uses the Y channel in YCbCr")
    parser.add_argument("--metrics", default=DEFAULT_METRICS,
                        help=f"Comma-separated names; default: {DEFAULT_METRICS}; optional: dover")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, help="Record a declared checkpoint path and SHA256")
    parser.add_argument("--dry-run", action="store_true", help="Validate and write manifest; no model downloads")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dover-root", type=Path, help="Official DOVER repository with weights configured")
    parser.add_argument("--dover-opt", type=Path)
    parser.add_argument("--dover-python", default=sys.executable)
    parser.add_argument("--dover-repeats", type=int, default=3,
                        help="Mean official DOVER scores on QP0 yuv444p re-encodes; default: 3")
    parser.add_argument("--fps", type=float, default=24, help="FPS used for lossless DOVER re-encoding")
    args = parser.parse_args(argv)
    args.metrics = list(dict.fromkeys(x.strip().lower() for x in args.metrics.split(",") if x.strip()))
    if not args.metrics or set(args.metrics) - SUPPORTED:
        parser.error(f"--metrics must be chosen from {', '.join(sorted(SUPPORTED))}")
    if "dover" in args.metrics and not args.dover_root:
        parser.error("--metrics dover requires --dover-root")
    if args.dover_repeats < 1:
        parser.error("--dover-repeats must be >=1")
    if args.config:
        tokens = sys.argv[1:] if argv is None else argv
        local_flags = {"--dataset", "--gt-dir", "--gt-offset", "--result-offset", "--pair-mode",
                       "--frame-policy", "--spatial", "--crop-border", "--fps"}
        invalid = {token.split("=")[0] for token in tokens} & local_flags
        if invalid:
            parser.error(f"With --config set dataset options inside JSON, not {', '.join(sorted(invalid))}")
    return args


def main(argv=None):
    args = parse_args(argv)
    specs = load_specs(args)
    checkpoint = checkpoint_metadata(args.checkpoint)
    # Preflight report collisions before starting a multi-dataset run.
    report_name = "validation.json" if args.dry_run else "metrics_results.json"
    for spec in specs:
        target = args.output_dir / spec["name"] / report_name
        if target.exists() and not args.overwrite:
            raise ValueError(f"Output exists: {target}; use --overwrite")
    if not args.dry_run and args.overwrite:
        (args.output_dir / "metrics_summary.csv").unlink(missing_ok=True)
    if not args.dry_run:
        import numpy as np
        import torch
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; select --device cpu")
    reports, iqa_cache = [], {}
    for spec in specs:
        report = evaluate(spec, args, checkpoint, iqa_cache)
        reports.append(report)
        if not args.dry_run:
            write_summary(args.output_dir / "metrics_summary.csv", reports)
            print(json.dumps({"dataset": spec["name"], "average": report["average"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, ImportError, subprocess.CalledProcessError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
