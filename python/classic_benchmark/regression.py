"""Compare two Classic runs against the same suite and original captures."""

import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import statistics
from tempfile import TemporaryDirectory

from PIL import Image

from .capture import cases, frame_stem
from .pixels import difference_mask, playfield


def load_report(directory: Path):
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if report.get("schema_version", 1) != 1:
        raise ValueError(f"Unsupported report version in {directory}")
    rows = {row["frame"]: row for row in report["results"]}
    if len(rows) != report["frames"] or len(rows) != len(report["results"]):
        raise ValueError(f"Invalid frame count in {directory}")
    return report, rows


def screenshot(directory, row, suffix):
    path = directory / f"{frame_stem(row['frame'])}-{suffix}.png"
    data = path.read_bytes()
    key = "actual_sha256" if suffix == "web" else "reference_sha256"
    if hashlib.sha256(data).hexdigest() != row[key]:
        raise ValueError(f"Screenshot differs from its recorded digest: {path}")
    image = Image.open(BytesIO(data))
    if list(image.size) != row["resolution"]:
        image.close()
        raise ValueError(f"Unexpected screenshot size: {path}")
    return path, image


def save_mask(path, mask):
    image = Image.fromarray(mask.astype("uint8"))
    image.putpalette([28, 31, 33, 255, 118, 66])
    image.save(path)


def compare_frame(baseline, candidate, old, new, images, frame):
    if old["resolution"] != new["resolution"] or old.get("reference_sha256") != new.get("reference_sha256"):
        raise ValueError(f"{frame}: baseline and candidate use different originals or resolutions")
    old_path, old_image = screenshot(baseline, old, "web")
    with old_image:
        new_path, new_image = screenshot(candidate, new, "web")
        with new_image:
            shutil.copyfile(old_path, images / "baseline.png")
            shutil.copyfile(new_path, images / "candidate.png")
            mask = difference_mask(old_image, new_image)
            count = int(mask.sum())
            if count:
                save_mask(images / "web-diff.png", mask)
            result = {
                "web_changed_pixels": count,
                "web_changed_percent": 100 * count / mask.size,
                "web_playfield_changed_percent": 100 * float(playfield(mask).mean()),
            }
            if "reference_sha256" in new:
                path, original = screenshot(candidate, new, "reference")
                with original:
                    shutil.copyfile(path, images / "original.png")
                    save_mask(images / "original-diff.png", difference_mask(original, new_image))
                result.update(
                    baseline_original_percent=old["exact_percent"],
                    candidate_original_percent=new["exact_percent"],
                    original_delta_pp=100 * (new["exact_pixels"] - old["exact_pixels"]) / mask.size,
                    playfield_delta_pp=new["playfield_exact_percent"] - old["playfield_exact_percent"],
                )
    result["state_changes"] = [field for field in ("turn", "ticks", "total_ticks", "score", "current", "next",
                                                  "player_x", "can_drop", "termination_reason", "objects")
                               if field in old and field in new and old[field] != new[field]]
    return result


def write_report(output, summary):
    data = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (output / "comparison.json").write_text(data + "\n", encoding="utf-8")
    template = Path(__file__).with_name("regression.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(template.replace("{{data}}", data.replace("<", "\\u003c")), encoding="utf-8")


def replay_turns(directory, case, run, report):
    if not run["drops"]:
        return {}
    label = case if "schema_version" in report else run["resolution"][1]
    path = directory / f"replay-{label}.jsonl"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        next(stream, None)  # Build and configuration header
        turns = (json.loads(line) for line in stream)
        return {row["turn"]: row for row in turns}


def replay_differences(baseline, candidate, previous, current, runs):
    cases = {}
    for case, run, _ in runs:
        old = replay_turns(baseline, case, run, previous)
        new = replay_turns(candidate, case, run, current)
        if not old or not new:
            continue
        differences = []
        for turn in sorted(old.keys() | new.keys()):
            before, after = old.get(turn, {}), new.get(turn, {})
            fields = [field for field in ("score", "merge_events", "termination_reason")
                      if before.get(field) != after.get(field)]
            if fields:
                differences.append(dict(turn=turn, fields=fields, baseline_score=before.get("score"),
                                        candidate_score=after.get("score"),
                                        baseline_merges=before.get("merge_events"),
                                        candidate_merges=after.get("merge_events"),
                                        baseline_termination=before.get("termination_reason"),
                                        candidate_termination=after.get("termination_reason")))
        if differences:
            cases[case] = differences
    return cases


def compare_reports(baseline: str | Path, candidate: str | Path, output: str | Path, *,
                    max_original_loss_pp: float | None = None,
                    max_web_change_pp: float | None = None) -> dict:
    """Compare captured reports offline. Thresholds apply to each frame, in percentage points."""
    for limit in (max_original_loss_pp, max_web_change_pp):
        if limit is not None and (not math.isfinite(limit) or not 0 <= limit <= 100):
            raise ValueError("Thresholds must be between 0 and 100 percentage points")
    baseline, candidate, output = map(Path, (baseline, candidate, output))
    previous, old_rows = load_report(baseline)
    current, new_rows = load_report(candidate)
    spec = json.loads((baseline / "scenes.json").read_text(encoding="utf-8"))
    if spec != json.loads((candidate / "scenes.json").read_text(encoding="utf-8")):
        raise ValueError("Baseline and candidate must use the same scene manifest")
    for field in ("profile", "raster", "chromium", "platform"):
        old_value, new_value = previous.get(field), current.get(field)
        if old_value is not None and new_value is not None and old_value != new_value:
            raise ValueError(f"Baseline and candidate use different {field}: {old_value} vs {new_value}")
    runs = list(cases(spec))
    expected = {frame for _, _, frames in runs for frame in frames}
    if previous.get("errors") or old_rows.keys() != expected:
        raise ValueError("Baseline report must contain every scene of a completed run")
    if new_rows.keys() - expected:
        raise ValueError("Candidate report contains frames absent from the scene manifest")
    if max_original_loss_pp is not None and any("reference_sha256" not in row for row in old_rows.values()):
        raise ValueError("An original pixel limit requires Steam reference captures in each scene")
    if output.exists():
        raise FileExistsError(f"Report output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".classic-report-") as workspace:
        staged = Path(workspace) / "report"
        staged.mkdir()
        rows, divergences, state_divergences = [], {}, {}
        for case, _, frames in runs:
            for frame in frames:
                old = old_rows[frame]
                new = new_rows.get(frame)
                row = dict(case=case, frame=frame, turn=old["turn"], ticks=old["ticks"],
                           resolution=old["resolution"], baseline_score=old["score"], failures=[])
                rows.append(row)
                if new is None:
                    row["failures"].append("missing_frame")
                    divergences.setdefault(case, frame)
                    continue
                row.update(candidate_score=new["score"], images=f"frames/{len(rows)}")
                images = staged / row["images"]
                images.mkdir(parents=True)
                row.update(compare_frame(baseline, candidate, old, new, images, frame))
                if new.get("passes_99_exact") is False:
                    row["failures"].append("below_99_percent")
                if new.get("state_ok") is False:
                    row["failures"].append("unexpected_state")
                if max_original_loss_pp is not None and row["original_delta_pp"] < -max_original_loss_pp:
                    row["failures"].append("original_loss")
                if max_web_change_pp is not None and row["web_changed_percent"] > max_web_change_pp:
                    row["failures"].append("web_change")
                if row["failures"] or row["state_changes"] or row["web_changed_pixels"]:
                    divergences.setdefault(case, frame)
                if row["state_changes"]:
                    state_divergences.setdefault(case, frame)
        original_deltas = [row["original_delta_pp"] for row in rows if "original_delta_pp" in row]
        changed = [row for row in rows if row.get("web_changed_pixels", 0)]
        summary = dict(schema_version=1, profile=current["profile"], raster=current["raster"],
                       chromium=current["chromium"], frames=len(rows), measured=len(new_rows),
                       changed_frames=len(changed), errors=current.get("errors", []),
                       original_mean_delta_pp=statistics.mean(original_deltas) if original_deltas else None,
                       worst_original_delta_pp=min(original_deltas, default=None),
                       worst_web_change_pp=max((row["web_changed_percent"] for row in changed), default=0),
                       max_original_loss_pp=max_original_loss_pp, max_web_change_pp=max_web_change_pp,
                       failed_frames=sum(bool(row["failures"]) for row in rows),
                       first_divergence=divergences, first_state_divergence=state_divergences,
                       replay_differences=replay_differences(baseline, candidate, previous, current, runs), results=rows)
        summary["ok"] = not summary["failed_frames"] and not summary["errors"]
        write_report(staged, summary)
        staged.rename(output)
    return summary
