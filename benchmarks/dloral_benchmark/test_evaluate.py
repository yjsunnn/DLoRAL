"""Protocol tests; optional real CPU smoke: DLORAL_RUN_PYIQA_SMOKE=1."""
import contextlib
import csv
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from PIL import Image

MODULE = Path(__file__).with_name("evaluate.py")
SPEC = importlib.util.spec_from_file_location("dloral_benchmark_evaluate", MODULE)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def image(self, relative, value=32, size=(32, 32)):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, (value, value, value)).save(path)
        return path

    def args(self, *extra):
        return evaluation.parse_args([
            "--result-dir", str(self.root / "result"), "--dataset", "test",
            "--output-dir", str(self.root / "out"), "--device", "cpu", *extra,
        ])

    def config(self, entries):
        path = self.root / "config.json"
        path.write_text(json.dumps({"datasets": entries}))
        return path


class ProtocolTests(Fixture):
    def test_natural_sort_and_ignore_prompt(self):
        self.image("result/clip/frame_10.png")
        self.image("result/clip/frame_2.png")
        (self.root / "result/clip/prompt.txt").write_text("ignored")
        videos = evaluation.collect(self.root / "result")
        self.assertEqual(list(videos), ["clip"])
        self.assertEqual([p.name for p in videos["clip"]], ["frame_2.png", "frame_10.png"])

    def test_single_sequence_root(self):
        self.image("result/f.png")
        self.assertEqual(list(evaluation.collect(self.root / "result")), ["."])

    def test_empty_input_is_error(self):
        (self.root / "result").mkdir()
        with self.assertRaisesRegex(ValueError, "No image sequences"):
            evaluation.collect(self.root / "result")

    def test_offsets_pair_sorted_indices_not_filenames(self):
        r, g, info = evaluation.aligned_frames(["frame_1", "frame_2"], ["000", "001", "002"], gt_offset=1)
        self.assertEqual(r, ["frame_1", "frame_2"])
        self.assertEqual(g, ["001", "002"])
        self.assertEqual(info["gt_tail_dropped"], 0)

    def test_both_offsets(self):
        r, g, _ = evaluation.aligned_frames([0, 1, 2], [4, 5, 6, 7], 1, 2)
        self.assertEqual((r, g), ([1, 2], [6, 7]))

    def test_mismatch_and_explicit_truncation(self):
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            evaluation.aligned_frames([1], [1, 2])
        r, g, info = evaluation.aligned_frames([1], [1, 2], policy="truncate")
        self.assertEqual((r, g), ([1], [1]))
        self.assertEqual(info["gt_tail_dropped"], 1)

    def test_invalid_offsets(self):
        for offset in (-1, 1):
            with self.assertRaises(ValueError):
                evaluation.aligned_frames([1], [1], gt_offset=offset)

    def test_exact_names_fail_then_order_pairs(self):
        self.image("result/pred/f.png")
        self.image("gt/original/f.png")
        spec = {"result_dir": self.root / "result", "gt_dir": self.root / "gt"}
        with self.assertRaisesRegex(ValueError, "names differ"):
            evaluation.build_plan(spec)
        _, paired = evaluation.build_plan(dict(spec, pair_mode="order"))
        self.assertEqual(paired["pred"][2]["gt_video"], "original")

    def test_video_map_and_duplicate_rejection(self):
        self.image("result/a/f.png")
        self.image("result/b/f.png")
        self.image("gt/x/f.png")
        self.image("gt/y/f.png")
        spec = {"result_dir": self.root / "result", "gt_dir": self.root / "gt"}
        _, paired = evaluation.build_plan(dict(spec, video_map={"a": "y", "b": "x"}))
        self.assertEqual(paired["a"][2]["gt_video"], "y")
        with self.assertRaisesRegex(ValueError, "unique"):
            evaluation.build_plan(dict(spec, video_map={"a": "x", "b": "x"}))

    def test_config_relative_paths_and_defaults(self):
        path = self.config([{"name": "UDM10", "result_dir": "result"}])
        args = evaluation.parse_args(["--config", str(path), "--output-dir", str(self.root / "out")])
        spec = evaluation.load_specs(args)[0]
        self.assertEqual(spec["result_dir"], str(self.root / "result"))
        self.assertEqual(spec["spatial"], "error")
        self.assertEqual(spec["frame_policy"], "strict")

    def test_config_invalid_names_duplicates_offsets(self):
        for entries in (
            [{"name": "../escape", "result_dir": "result"}],
            [{"name": "x", "result_dir": "result"}, {"name": "x", "result_dir": "result"}],
            [{"name": "x", "result_dir": "result", "gt_offset": -1}],
            [{"name": "x", "result_dir": "result", "fps": float("inf")}],
            [{"name": "VideoLQ", "result_dir": "result", "gt_dir": "gt"}],
        ):
            path = self.config(entries)
            args = evaluation.parse_args(["--config", str(path), "--output-dir", str(self.root / "out")])
            with self.assertRaises(ValueError):
                evaluation.load_specs(args)

    def test_config_does_not_silently_ignore_cli_alignment(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluation.parse_args(["--config", "config.json", "--gt-offset", "1",
                                   "--output-dir", "out"])

    def test_mean_over_videos_not_frames(self):
        avg, all_frames = evaluation.aggregate({"a": {"psnr": [10, 10, 10]}, "b": {"psnr": [30]}})
        self.assertEqual(avg["psnr"], 20)
        self.assertEqual(all_frames["psnr"], 15)

    def test_nonfinite_json(self):
        avg, _ = evaluation.aggregate({"a": {"psnr": ["Infinity", 10]}})
        self.assertEqual(avg["psnr"], "Infinity")
        with self.assertRaises(ValueError):
            evaluation.encode_score(math.nan)
        path = self.root / "report.json"
        evaluation.atomic_json(path, avg)
        self.assertEqual(json.loads(path.read_text()), {"psnr": "Infinity"})

    def test_atomic_failure_keeps_previous_report(self):
        path = self.root / "report.json"
        evaluation.atomic_json(path, {"ok": 1})
        with self.assertRaises(ValueError):
            evaluation.atomic_json(path, {"bad": math.nan})
        self.assertEqual(json.loads(path.read_text()), {"ok": 1})
        self.assertEqual(list(self.root.glob(".report.json.*")), [])

    def test_dry_run_spatial_error_and_explicit_resize(self):
        self.image("result/a/f.png", size=(32, 24))
        self.image("gt/a/f.png", size=(32, 32))
        args = self.args("--gt-dir", str(self.root / "gt"), "--dry-run")
        spec = evaluation.load_specs(args)[0]
        with self.assertRaisesRegex(ValueError, "Spatial mismatch"):
            evaluation.evaluate(spec, args, None, {})
        spec["spatial"] = "resize_result"
        report = evaluation.evaluate(spec, args, None, {})
        self.assertNotIn("average", report)
        self.assertTrue((self.root / "out/test/validation.json").is_file())

    def test_dry_run_no_model_import_and_saved_manifest(self):
        self.image("result/a/frame_0001.png")
        self.image("gt/a/00000000.png")
        self.image("gt/a/00000001.png")
        args = self.args("--gt-dir", str(self.root / "gt"), "--gt-offset", "1", "--dry-run")
        with mock.patch.object(evaluation, "IQA", side_effect=AssertionError("model initialized")):
            report = evaluation.evaluate(evaluation.load_specs(args)[0], args, None, {})
        self.assertTrue(report["manifest"]["a"]["gt_frames"][0].endswith("00000001.png"))

    def test_checkpoint_hash_is_declared_not_loaded(self):
        path = self.root / "model.pkl"
        path.write_bytes(b"abc")
        info = evaluation.checkpoint_metadata(path)
        self.assertEqual(info["sha256"],
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        self.assertIn("not proof", info["note"])

    def test_variable_size_rejected(self):
        self.image("result/a/1.png")
        self.image("result/a/2.png", size=(40, 32))
        args = self.args("--dry-run")
        with self.assertRaisesRegex(ValueError, "Variable-size"):
            evaluation.evaluate(evaluation.load_specs(args)[0], args, None, {})

    def test_no_gt_and_only_fr_cannot_report_success(self):
        self.image("result/a/1.png")
        args = self.args("--metrics", "psnr")
        with self.assertRaisesRegex(ValueError, "No applicable"):
            evaluation.evaluate(evaluation.load_specs(args)[0], args, None, {})

    def test_unverified_warp_is_not_a_supported_metric(self):
        self.assertEqual(evaluation.SUPPORTED, evaluation.FR | evaluation.NR | {"dover"})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--metrics", "warp_l1_raft")


class FakeIQA:
    def __init__(self, names, *args):
        self.settings = {name: {"test": True} for name in names}

    def score(self, name, image, gt=None):
        with Image.open(image) as data:
            return float(data.getpixel((0, 0))[0])


class IntegrationTests(Fixture):
    def test_nr_scope_is_not_truncated_with_fr(self):
        self.image("result/a/0.png", value=10)
        self.image("result/a/1.png", value=30)
        self.image("gt/a/0.png")
        args = self.args("--gt-dir", str(self.root / "gt"), "--frame-policy", "truncate",
                         "--metrics", "psnr,musiq")
        with mock.patch.object(evaluation, "IQA", FakeIQA), \
                mock.patch.object(evaluation, "load_tensor", side_effect=lambda p, d: p), \
                mock.patch.object(evaluation, "prepare_fr", side_effect=lambda r, g, *a: (r, g)):
            report = evaluation.evaluate(evaluation.load_specs(args)[0], args, None, {})
        self.assertEqual(report["average"], {"musiq": 20.0, "psnr": 10.0})
        self.assertEqual(report["manifest"]["a"]["result_tail_dropped"], 1)
        saved = json.loads((self.root / "out/test/metrics_results.json").read_text())
        self.assertEqual(saved["per_video"]["a"]["per_frame"]["musiq"], [10, 30])
        with (self.root / "out/test/metrics_summary.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_overwrite_failure_does_not_leave_stale_success(self):
        self.image("result/a/0.png")
        output = self.root / "out/test"
        output.mkdir(parents=True)
        (output / "metrics_results.json").write_text('{"old": true}')
        (output / "metrics_summary.csv").write_text("old")
        args = self.args("--metrics", "musiq", "--overwrite")
        with mock.patch.object(evaluation, "IQA", side_effect=ValueError("test model failure")):
            with self.assertRaisesRegex(ValueError, "model failure"):
                evaluation.evaluate(evaluation.load_specs(args)[0], args, None, {})
        self.assertFalse((output / "metrics_results.json").exists())
        self.assertFalse((output / "metrics_summary.csv").exists())

    def test_dover_repeats_parse_validate_and_invalidate_old_csv(self):
        frame = self.image("result/a/0.png")
        output = self.root / "output"
        output.mkdir()
        dover = self.root / "DOVER"
        dover.mkdir()
        (dover / "evaluate_a_set_of_videos.py").write_text("# mock entry point\n")
        args = self.args("--metrics", "dover", "--dover-root", str(dover))
        repeat = []

        def fake_run(command, **kwargs):
            target = Path(command[command.index("-out") + 1])
            self.assertFalse(target.exists(), "stale CSV was not removed")
            repeat.append(10.0 * (len(repeat) + 1))
            target.write_text(
                "path, aesthetic score, technical score, overall/final score\n"
                f"video_000000.mp4, 1, 2, {repeat[-1]}\n")

        (output / "dover_01.csv").write_text("stale")
        with mock.patch.object(evaluation, "encode_lossless") as encoder, \
                mock.patch.object(evaluation.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(evaluation.shutil, "which", return_value="/usr/bin/ffmpeg"):
            scores = evaluation.evaluate_dover({"a": [frame]}, output, args, 24)
        self.assertEqual(scores["a"], [10, 20, 30])
        self.assertEqual(encoder.call_count, 1)

    def test_dover_report_with_custom_opt_is_serializable(self):
        self.image("result/a/0.png")
        opt = self.root / "dover.yml"
        args = self.args("--metrics", "dover", "--dover-root", str(self.root), "--dover-opt", str(opt))
        with mock.patch.object(evaluation, "evaluate_dover", return_value={"a": [10.0, 20.0, 30.0]}):
            evaluation.evaluate(evaluation.load_specs(args)[0], args, None, {})
        report = json.loads((self.root / "out/test/metrics_results.json").read_text())
        self.assertEqual(report["dover"]["opt"], str(opt.resolve()))
        self.assertEqual(report["average"]["dover"], 20)

    def test_dover_missing_video_is_error(self):
        frame = self.image("result/a/0.png")
        output = self.root / "output"
        output.mkdir()
        dover = self.root / "DOVER"
        dover.mkdir()
        (dover / "evaluate_a_set_of_videos.py").write_text("# mock entry point\n")
        args = self.args("--metrics", "dover", "--dover-root", str(dover))

        def fake_run(command, **kwargs):
            Path(command[command.index("-out") + 1]).write_text(
                "path, aesthetic score, technical score, overall/final score\n")

        with mock.patch.object(evaluation, "encode_lossless"), \
                mock.patch.object(evaluation.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(evaluation.shutil, "which", return_value="/usr/bin/ffmpeg"):
            with self.assertRaisesRegex(ValueError, "skipped videos"):
                evaluation.evaluate_dover({"a": [frame]}, output, args, 24)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools unavailable")
    def test_actual_lossless_encoder_keeps_frame_count_and_size(self):
        frames = [self.image(f"result/a/{i}.png", value=32 + i, size=(33, 25)) for i in range(3)]
        output = self.root / "video.mp4"
        evaluation.encode_lossless(frames, output, 24)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,nb_read_frames,pix_fmt",
             "-of", "json", str(output)], capture_output=True, text=True, check=True)
        info = json.loads(probe.stdout)["streams"][0]
        self.assertEqual((info["width"], info["height"], info["nb_read_frames"]), (33, 25, "3"))
        self.assertEqual(info["pix_fmt"], "yuv444p")

    @unittest.skipUnless(os.environ.get("DLORAL_RUN_PYIQA_SMOKE") == "1", "optional real pyiqa CPU test")
    def test_real_pyiqa_cpu_cli(self):
        # A nonconstant fixture exercises SSIM more usefully than a flat image.
        image = Image.new("RGB", (32, 32))
        image.putdata([(x * 7 % 256, y * 7 % 256, (x + y) * 3 % 256)
                       for y in range(32) for x in range(32)])
        for folder in ("result/a", "gt/a"):
            path = self.root / folder
            path.mkdir(parents=True)
            image.save(path / "0.png")
        evaluation.main([
            "--dataset", "smoke", "--result-dir", str(self.root / "result"),
            "--gt-dir", str(self.root / "gt"), "--metrics", "psnr,ssim",
            "--device", "cpu", "--output-dir", str(self.root / "out"),
        ])
        report = json.loads((self.root / "out/smoke/metrics_results.json").read_text())
        self.assertAlmostEqual(report["average"]["ssim"], 1, places=5)
        # Some pyiqa versions cap exact-image PSNR numerically.
        self.assertGreaterEqual(float(report["average"]["psnr"]), 80)

    @unittest.skipUnless(os.environ.get("DLORAL_RUN_PYIQA_SMOKE") == "1", "optional real pyiqa CPU test")
    def test_rgb_y_and_resize_options(self):
        import torch
        rgb = evaluation.IQA({"psnr"}, "cpu", "rgb")
        y = evaluation.IQA({"psnr"}, "cpu", "y")
        a = torch.full((1, 3, 32, 32), 100 / 255)
        b = torch.full((1, 3, 32, 32), 110 / 255)
        expected = 20 * math.log10(255 / 10)
        self.assertAlmostEqual(rgb.score("psnr", a, b), expected, places=3)
        self.assertGreater(y.score("psnr", a, b), rgb.score("psnr", a, b))
        result, gt = evaluation.prepare_fr(a[..., :24, :], b, "resize_result", 4)
        self.assertEqual(tuple(result.shape), (1, 3, 24, 24))
        self.assertEqual(result.shape, gt.shape)
        with self.assertRaisesRegex(ValueError, "Spatial mismatch"):
            evaluation.prepare_fr(a[..., :24, :], b, "error", 0)

    @unittest.skipUnless(os.environ.get("DLORAL_RUN_PYIQA_SMOKE") == "1", "optional CLI test with torch")
    def test_four_dataset_cli_and_complete_summary(self):
        specs = []
        for name in ("UDM10", "SPMCS", "RealVSR", "VideoLQ"):
            self.image(f"{name}/result/clip/frame_1.png", value=40)
            spec = {"name": name, "result_dir": f"{name}/result"}
            if name != "VideoLQ":
                self.image(f"{name}/gt/clip/0.png")
                self.image(f"{name}/gt/clip/1.png")
                spec.update(gt_dir=f"{name}/gt", gt_offset=1)
            specs.append(spec)
        path = self.config(specs)
        with mock.patch.object(evaluation, "IQA", FakeIQA), \
                mock.patch.object(evaluation, "load_tensor", side_effect=lambda p, d: p), \
                mock.patch.object(evaluation, "prepare_fr", side_effect=lambda r, g, *a: (r, g)):
            evaluation.main(["--config", str(path), "--output-dir", str(self.root / "out"),
                             "--metrics", "psnr,musiq", "--device", "cpu"])
        for name in ("UDM10", "SPMCS", "RealVSR", "VideoLQ"):
            report = json.loads((self.root / f"out/{name}/metrics_results.json").read_text())
            expected = {"musiq": 40} if name == "VideoLQ" else {"musiq": 40, "psnr": 40}
            self.assertEqual(report["average"], expected)
            self.assertNotIn("warp_protocol", report)
        with (self.root / "out/metrics_summary.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 7)


if __name__ == "__main__":
    unittest.main()
