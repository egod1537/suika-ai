import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from classic_benchmark import compare_reports
from classic_benchmark.pixels import compare


class ClassicRegression(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.original = Image.new("RGB", (10, 10))
        self.original.putpixel((9, 9), (255, 224, 32))

    def run_report(self, name, changed=(), *, missing=False, chromium="156", reference=True, score=0):
        directory = self.root / name
        directory.mkdir()
        manifest = {"runs": [{"id": "opening", "aims": [["start/001", 5, 0]], "drops": []}]}
        (directory / "scenes.json").write_text(json.dumps(manifest), encoding="utf-8")
        rows = []
        errors = []
        if missing:
            errors.append(dict(case="opening", message="Browser stopped before the checkpoint"))
        else:
            web = self.original.copy()
            for x, y in changed:
                web.putpixel((x, y), (0, 128, 255))
            path = directory / "start-001-web.png"
            web.save(path)
            row = dict(frame="start/001", resolution=[10, 10], turn=0, ticks=0, score=score,
                       actual_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            if reference:
                path = directory / "start-001-reference.png"
                self.original.save(path)
                row.update(compare(self.original, web, include_playfield=True),
                           reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            rows.append(row)
        metrics = dict(profile="mesa", raster="canvas", chromium=chromium,
                       frames=len(rows), results=rows, errors=errors)
        (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return directory

    def test_equal_original_score_can_hide_different_pixels(self):
        baseline = self.run_report("base", [(0, 0)])
        candidate = self.run_report("next", [(5, 4)], score=3)
        report = compare_reports(baseline, candidate, self.root / "diff", max_web_change_pp=1)
        frame, = report["results"]
        self.assertEqual(frame["original_delta_pp"], 0)
        self.assertEqual(frame["web_changed_pixels"], 2)
        self.assertEqual(frame["failures"], ["web_change"])
        self.assertEqual(frame["state_changes"], ["score"])
        self.assertEqual(report["first_divergence"], {"opening": "start/001"})
        self.assertFalse(report["ok"])
        with Image.open(self.root / "diff/frames/1/web-diff.png") as mask:
            self.assertEqual(mask.convert("RGB").getpixel((5, 4)), (255, 118, 66))

    def test_original_loss_is_independent_of_direct_change(self):
        baseline = self.run_report("base")
        candidate = self.run_report("next", [(5, 4)])
        report = compare_reports(baseline, candidate, self.root / "diff",
                                 max_original_loss_pp=.5, max_web_change_pp=1)
        self.assertEqual(report["worst_original_delta_pp"], -1)
        self.assertEqual(report["results"][0]["failures"], ["original_loss"])

    def test_web_only_suite_has_no_original_score(self):
        baseline = self.run_report("base", reference=False)
        candidate = self.run_report("next", reference=False)
        report = compare_reports(baseline, candidate, self.root / "diff", max_web_change_pp=0)
        self.assertTrue(report["ok"])
        self.assertIsNone(report["worst_original_delta_pp"])
        self.assertFalse((self.root / "diff/frames/1/original.png").exists())

    def test_incomplete_candidate_is_reported(self):
        baseline = self.run_report("base")
        candidate = self.run_report("next", missing=True)
        report = compare_reports(baseline, candidate, self.root / "diff")
        self.assertFalse(report["ok"])
        self.assertEqual(report["results"][0]["failures"], ["missing_frame"])
        self.assertEqual(report["errors"][0]["case"], "opening")

    def test_browser_mismatch_cannot_be_scored_as_regression(self):
        baseline = self.run_report("base")
        candidate = self.run_report("next", chromium="153")
        with self.assertRaisesRegex(ValueError, "different chromium"):
            compare_reports(baseline, candidate, self.root / "diff")

    def test_modified_artifact_is_rejected(self):
        baseline = self.run_report("base")
        candidate = self.run_report("next")
        (candidate / "start-001-web.png").write_bytes(b"not the original artifact")
        with self.assertRaisesRegex(ValueError, "recorded digest"):
            compare_reports(baseline, candidate, self.root / "diff")
        self.assertFalse((self.root / "diff").exists())

    def test_reports_merge_differences_between_screenshot_checkpoints(self):
        baseline = self.run_report("base", reference=False)
        candidate = self.run_report("next", reference=False)
        for directory, events in ((baseline, []), (candidate, [{"points": 6}])):
            scenes = directory / "scenes.json"
            manifest = json.loads(scenes.read_text(encoding="utf-8"))
            case, = manifest["runs"]
            case.update(resolution=[10, 10], drops=[{"x": 5, "frames": []}])
            scenes.write_text(json.dumps(manifest), encoding="utf-8")
            (directory / "replay-10.jsonl").write_text(
                "{}\n" + json.dumps(dict(turn=1, score=0, merge_events=events)) + "\n", encoding="utf-8"
            )
        report = compare_reports(baseline, candidate, self.root / "diff")
        self.assertEqual(report["changed_frames"], 0)
        change, = report["replay_differences"]["opening"]
        self.assertEqual(change["turn"], 1)
        self.assertEqual(change["fields"], ["merge_events"])


if __name__ == "__main__":
    unittest.main()
