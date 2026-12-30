#!/usr/bin/env python3
"""Compute video super-resolution metrics from saved frames."""
import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FR = ("psnr", "ssim", "lpips", "dists")
NR = ("brisque", "musiq", "clipiqa", "maniqa")
METRICS = FR + NR + ("ewarp", "dover")
DEFAULTS = {"gt_dir": None, "gt_offset": 0, "result_offset": 0, "pair_mode": "name",
            "spatial": "error", "crop_border": 0, "fps": 24}


def natural_key(value):
    return [(1, int(x)) if x.isdigit() else (0, x.lower()) for x in re.split(r"(\d+)", str(value))]


def collect(root):
    root = Path(root)
    videos = {}
    for directory in sorted((p for p in root.rglob("*") if p.is_dir()), key=natural_key):
        frames = sorted((p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
                        key=lambda p: natural_key(p.name))
        if frames:
            videos[directory.relative_to(root).as_posix()] = frames
    if not videos:
        raise ValueError(f"No frames found under {root}")
    return videos


def pair_videos(videos, spec):
    gt = collect(spec["gt_dir"])
    if len(videos) != len(gt):
        raise ValueError(f"Video count mismatch: {len(videos)} vs {len(gt)}")
    names = dict(zip(videos, gt)) if spec["pair_mode"] == "order" else {name: name for name in videos}
    pairs = {}
    for name, gt_name in names.items():
        result_frames = videos[name][spec["result_offset"]:]
        gt_frames = gt[gt_name][spec["gt_offset"]:]
        if len(result_frames) != len(gt_frames):
            raise ValueError(f"Frame count mismatch in {name}: {len(result_frames)} vs {len(gt_frames)}")
        pairs[name] = result_frames, gt_frames
    return pairs


def load_tensor(path, device):
    with Image.open(path) as image:
        data = np.array(image.convert("RGB"))
    return torch.from_numpy(data).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0


def prepare_fr(result, gt, spatial, border):
    if result.shape != gt.shape:
        if spatial != "resize_result":
            raise ValueError(f"Size mismatch: {tuple(result.shape[-2:])} vs {tuple(gt.shape[-2:])}")
        result = F.interpolate(result, size=gt.shape[-2:], mode="bilinear", align_corners=False).clamp(0, 1)
    if border:
        result, gt = (x[..., border:-border, border:-border] for x in (result, gt))
    return result, gt


def create_iqa(name, args):
    import pyiqa
    options = {}
    if name in ("psnr", "ssim"):
        options = {"test_y_channel": args.color_space == "y", "color_space": "ycbcr"}
    return pyiqa.create_metric(name, device=args.device, **options).eval()


def backward_warp(image, flow):
    height, width = image.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=image.device, dtype=image.dtype),
                          torch.arange(width, device=image.device, dtype=image.dtype), indexing="ij")
    grid = torch.stack((2 * (x + flow[:, 0]) / (width - 1) - 1,
                        2 * (y + flow[:, 1]) / (height - 1) - 1), dim=-1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)


class RaftWarpingError:
    def __init__(self, device):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.device = device
        self.model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()

    def flow(self, source, target):
        height, width = source.shape[-2:]
        # RAFT needs sides divisible by 8 and at least 128 pixels.
        pad = (0, max(128, math.ceil(width / 8) * 8) - width,
               0, max(128, math.ceil(height / 8) * 8) - height)
        source, target = (F.pad(x * 2 - 1, pad, mode="replicate") for x in (source, target))
        return self.model(source, target, num_flow_updates=12)[-1][..., :height, :width]

    def score(self, previous, current, guide_previous, guide_current):
        flow = self.flow(guide_current, guide_previous)
        error = (backward_warp(previous, flow) - current).abs().mean().item() * 255
        return error * 1000 / sum(current.shape[-2:])

    def __call__(self, frames, guides):
        scores, previous = [], None
        for frame, guide_path in zip(frames, guides):
            image = load_tensor(frame, self.device)
            guide = image if guide_path == frame else load_tensor(guide_path, self.device)
            if guide.shape != image.shape:
                guide = F.interpolate(guide, size=image.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
            if previous is not None:
                scores.append(self.score(previous[0], image, previous[1], guide))
            previous = image, guide
        return scores


def encode_lossless(frames, output, fps):
    with Image.open(frames[0]) as image:
        width, height = image.size
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
               "-an", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for frame in frames:
            with Image.open(frame) as image:
                process.stdin.write(image.convert("RGB").tobytes())
    if process.returncode:
        raise RuntimeError(f"ffmpeg failed for {output}")


def evaluate_dover(videos, output, args, fps):
    root = args.dover_root.resolve()
    scores = {name: [] for name in videos}
    with tempfile.TemporaryDirectory(dir=output) as temp:
        files = {f"video_{i:06d}.mp4": name for i, name in enumerate(videos)}
        for filename, name in files.items():
            encode_lossless(videos[name], Path(temp) / filename, fps)
        for repeat in range(args.dover_repeats):
            csv_path = output / f"dover_{repeat + 1:02d}.csv"
            csv_path.unlink(missing_ok=True)
            command = [args.dover_python, "evaluate_a_set_of_videos.py", "-in", temp,
                       "-out", str(csv_path), "-d", args.device]
            if args.dover_opt:
                command += ["-o", str(args.dover_opt.resolve())]
            subprocess.run(command, cwd=root, check=True)
            with csv_path.open(newline="") as stream:
                for row in csv.DictReader(stream, skipinitialspace=True):
                    scores[files[Path(row["path"].strip()).name]].append(float(row["overall/final score"]))
    return scores


@torch.inference_mode()
def evaluate(spec, args, models):
    output = args.output_dir.resolve() / spec["name"]
    output.mkdir(parents=True, exist_ok=True)
    videos = collect(spec["result_dir"])
    pairs = pair_videos(videos, spec) if spec["gt_dir"] else {}
    fr = [m for m in args.metrics if m in FR and pairs]
    nr = [m for m in args.metrics if m in NR]
    for name in fr + nr:
        if name not in models:
            models[name] = create_iqa(name, args)
    if "ewarp" in args.metrics and "ewarp" not in models:
        models["ewarp"] = RaftWarpingError(args.device)

    per_frame = {}
    for name, frames in videos.items():
        row = per_frame[name] = {metric: [] for metric in fr + nr}
        if nr:
            for frame in frames:
                image = load_tensor(frame, args.device)
                for metric in nr:
                    row[metric].append(models[metric](image).item())
        if fr:
            for result_path, gt_path in zip(*pairs[name]):
                result, gt = prepare_fr(load_tensor(result_path, args.device), load_tensor(gt_path, args.device),
                                        spec["spatial"], spec["crop_border"])
                for metric in fr:
                    row[metric].append(models[metric](result, gt).item())
        if "ewarp" in args.metrics:
            row["ewarp"] = models["ewarp"](*pairs.get(name, (frames, frames)))
        print(f"[{spec['name']}] {name}: { {m: round(mean(v), 4) for m, v in row.items()} }", flush=True)
    if "dover" in args.metrics:
        for name, values in evaluate_dover(videos, output, args, spec["fps"]).items():
            per_frame[name]["dover"] = values

    per_video = {name: {m: mean(v) for m, v in row.items()} for name, row in per_frame.items()}
    active = [m for m in args.metrics if m in next(iter(per_video.values()))]
    average = {m: mean(row[m] for row in per_video.values()) for m in active}
    report = {"dataset": spec["name"], "settings": {**spec, "color_space": args.color_space},
              "average": average, "per_video": per_video, "per_frame": per_frame}
    (output / "metrics_results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def load_specs(args):
    if args.config:
        specs, base = json.loads(args.config.read_text())["datasets"], args.config.resolve().parent
    else:
        specs, base = [{"name": args.dataset, "result_dir": args.result_dir,
                        **{key: getattr(args, key) for key in DEFAULTS}}], Path.cwd()
    specs = [{**DEFAULTS, **spec} for spec in specs]
    for spec in specs:
        for key in ("result_dir", "gt_dir"):
            if spec[key]:
                spec[key] = str((base / Path(spec[key]).expanduser()).resolve())
    return specs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="JSON with a datasets list; paths are relative to the file")
    source.add_argument("--result-dir", help="directory with one frame folder per video")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metrics", default=",".join(m for m in METRICS if m != "dover"),
                        help=f"comma-separated subset of: {', '.join(METRICS)}")
    parser.add_argument("--color-space", choices=["rgb", "y"], default="rgb", help="color space for PSNR/SSIM")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    dataset = parser.add_argument_group("dataset options for --result-dir")
    dataset.add_argument("--dataset", default="custom")
    dataset.add_argument("--gt-dir")
    dataset.add_argument("--gt-offset", type=int, default=0, help="number of leading GT frames to skip")
    dataset.add_argument("--result-offset", type=int, default=0, help="number of leading result frames to skip")
    dataset.add_argument("--pair-mode", choices=["name", "order"], default="name")
    dataset.add_argument("--spatial", choices=["error", "resize_result"], default="error")
    dataset.add_argument("--crop-border", type=int, default=0)
    dataset.add_argument("--fps", type=float, default=24)

    dover = parser.add_argument_group("DOVER options")
    dover.add_argument("--dover-root", type=Path, help="path to the DOVER repository")
    dover.add_argument("--dover-opt", type=Path)
    dover.add_argument("--dover-python", default=sys.executable)
    dover.add_argument("--dover-repeats", type=int, default=3)
    args = parser.parse_args(argv)
    args.metrics = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]
    unknown = set(args.metrics) - set(METRICS)
    if unknown:
        parser.error(f"unknown metrics: {', '.join(sorted(unknown))}")
    if "dover" in args.metrics and not args.dover_root:
        parser.error("dover requires --dover-root")
    return args


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    models, rows = {}, []
    for spec in load_specs(args):
        average = evaluate(spec, args, models)["average"]
        rows += [(spec["name"], metric, value) for metric, value in average.items()]
        print(json.dumps({"dataset": spec["name"], "average": average}), flush=True)
        with (args.output_dir / "metrics_summary.csv").open("w", newline="") as stream:
            csv.writer(stream).writerows([("dataset", "metric", "value"), *rows])


if __name__ == "__main__":
    main()
