"""Compare contour and pixel representations on the fixed Step 3 proposals."""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from contour_models.local_curve_vsa import LocalCurveVSA, direct_curve_error, local_curve_features
from contour_models.vsa_inference import PixelVSA
from .make_outline_benchmark import DEFAULT_OUTPUT, ROOT, write_csv
from .run_curved_connections import BOWS, path_accuracy, path_geometry, reference_arc


SEEDS = range(8)
EMPTY = np.empty((0, 2))


def read_rows(file):
    with file.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def curve_scores(reference, paths, models):
    ref = local_curve_features(reference)
    candidates = [local_curve_features(p) for p in paths.values()]
    scores = {"direct_curve": [direct_curve_error(ref, f) for f in candidates]}
    for seed, model in enumerate(models):
        scores[f"curve_seed_{seed}"] = model.errors_from_features(ref, candidates)
    return [{key: values[i] for key, values in scores.items()} for i in range(len(candidates))]


def raster(points, size):
    result = np.zeros(size, np.uint8)
    if len(points):
        cv2.polylines(result, [np.rint(points).astype(np.int32)], False, 1)
    return result.astype(bool)


def control_cases():
    # One-to-two-pixel displacements through the entire interior. Both ends
    # coincide, and the pixel sets are measured after drawing the polylines.
    for length in (24, 40, 56):
        x = 12 + np.arange(length + 1)
        t = np.linspace(0, 1, len(x))
        h = np.rint(.14 * length * 4 * t * (1 - t))
        offset = 1 + np.rint(np.sin(np.pi * t) ** 2)
        offset[[0, -1]] = 0
        for side in (-1, 1):
            def arc(height):
                return np.column_stack((x, 32 + side * height))
            reference = arc(h)
            paths = dict(identical=reference, nearby=arc(h - offset), straight=arc(0 * h),
                         opposite=arc(-h), deeper=arc(2 * h), open=EMPTY)
            yield length, side, reference, paths


def score_controls(models):
    rows = []
    size = (64, 80)
    pixel_models = [PixelVSA(size, dim=512, seed=s) for s in SEEDS]
    for length, side, reference, paths in control_cases():
        truth = raster(reference, size)
        drawing = np.stack([raster(p, size) for p in paths.values()])
        shared = (drawing & truth).sum(axis=(1, 2))
        assert shared[list(paths).index("nearby")] == 2
        residual = drawing.astype(np.float32) - truth
        # Residuals have few nonzero pixels. Use the original pixel vectors at
        # those coordinates to avoid summing thousands of zero contributions.
        pixel_errors = []
        for model in pixel_models:
            vectors = []
            for delta in residual.reshape(len(paths), -1):
                used = np.flatnonzero(delta)
                vectors.append((model.A[used] * delta[used, None]).sum(axis=0))
            pixel_errors.append(np.square(vectors).sum(axis=1))
        for i, (name, scores) in enumerate(zip(paths, curve_scores(reference, paths, models))):
            rows.append(dict(span=length, side=side, candidate=name, shared_pixels=int(shared[i]),
                             different_pixels=int(np.count_nonzero(residual[i])), **scores,
                             **{f"pixel_seed_{s}": pixel_errors[s][i] for s in SEEDS}))
    return rows


def development_cases(benchmark, step3):
    views = {Path(r["file"]).name: r for r in read_rows(benchmark / "answers/manifest.csv")
             if r["split"] == "development"}
    outlines = {}
    for gap in read_rows(step3 / "per_gap.csv"):
        view = views[gap["file"]]
        animal = view["animal"]
        if animal != gap["animal"] or gap["view"] != view["view"]:
            raise ValueError("Saved gap and development file key disagree")
        if animal not in outlines:
            mask = np.asarray(Image.open(benchmark / "answers" / f"{animal}_silhouette.png"), dtype=np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            outlines[animal] = max(contours, key=cv2.contourArea)[:, 0, :]
        start, end = [(int(gap[f"x{i}"]), int(gap[f"y{i}"])) for i in (1, 2)]
        paths = {str(bow): path_geometry(start, end, bow)[0] for bow in BOWS}
        paths["open"] = EMPTY
        arc = reference_arc(start, end, outlines[animal])
        yield gap, arc, paths


def winners(rows, column):
    values = np.array([r[column] for r in rows])
    return [r for r, tied in zip(rows, np.isclose(values, values.min(), atol=1e-8, rtol=0)) if tied]


def summarize(groups, column):
    counts = dict(gaps=0, blank_wins=0, blank_tied=0, drawn_wins=0, passing_path_wins=0,
                  passing_when_draw_required=0, any_path_passes=0, drawn_wins_where_none_pass=0,
                  blank_wins_where_none_pass=0)
    for rows in groups:
        best = winners(rows, column)
        has_blank = any(r["bow"] == "open" for r in best)
        available = any(r["passes"] for r in rows)
        counts["gaps"] += 1
        counts["blank_wins"] += int(has_blank and len(best) == 1)
        counts["blank_tied"] += int(has_blank and len(best) > 1)
        counts["drawn_wins"] += int(not has_blank)
        counts["passing_path_wins"] += int(all(r["passes"] for r in best))
        drawn = winners([r for r in rows if r["bow"] != "open"], column)
        counts["passing_when_draw_required"] += int(all(r["passes"] for r in drawn))
        counts["any_path_passes"] += int(available)
        counts["drawn_wins_where_none_pass"] += int(not available and not has_blank)
        counts["blank_wins_where_none_pass"] += int(not available and has_blank and len(best) == 1)
    return dict(scorer=column, **counts)


def example_figure(controls, examples, output):
    fig, axes = plt.subplots(1, len(examples), squeeze=False, figsize=(3.2 * len(examples), 3.95))
    axes = axes[0]
    for row, (ax, (title, arc, path, name)) in enumerate(zip(axes, examples)):
        if row == 0:
            ax.plot(*controls.T, color="#ba5720", lw=1.2, ls=":", label="Opposite bend")
        ax.plot(*arc.T, color="#106955", lw=2.6, label="Reference")
        ax.plot(*path.T, color="#375dbe", lw=1.6, ls="--", label="Candidate")
        ax.scatter(*path[[0, -1]].T, color="#182035", s=14, zorder=3)
        points = np.vstack((arc, path, controls)) if row == 0 else np.vstack((arc, path))
        half_width = max(np.ptp(points, axis=0)) * .6
        x, y = (points.min(axis=0) + points.max(axis=0)) / 2
        ax.set(aspect="equal", title=title, xlabel=name, xticks=[], yticks=[],
               xlim=(x-half_width, x+half_width), ylim=(y+half_width, y-half_width))
    fig.subplots_adjust(left=.025, right=.985, top=.87, bottom=.22, wspace=.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run(benchmark, step3, output):
    models = [LocalCurveVSA(seed=s) for s in SEEDS]
    controls = score_controls(models)
    pixels = {(r["file"], r["gap"], r["bow"]): r for r in read_rows(step3 / "vsa_reference_scores.csv")}
    groups, good_examples, poor_examples = [], [], []
    for gap, arc, paths in development_cases(benchmark, step3):
        rows = []
        for (bow, path), scores in zip(paths.items(), curve_scores(arc, paths, models)):
            pixel = pixels.pop((gap["file"], gap["gap"], bow))
            passes = path_accuracy(path, arc)[1] if len(path) else False
            rows.append(dict(animal=gap["animal"], view=gap["view"], file=gap["file"], gap=gap["gap"],
                             bow=bow, passes=passes, reference_points=len(arc),
                             different_pixels=int(pixel["different_pixels"]), **scores,
                             **{f"pixel_seed_{s}": float(pixel[f"vsa_error_seed_{s}"]) for s in SEEDS}))
        groups.append(rows)
        best = winners(rows, "curve_seed_0")
        if len(best) == 1 and best[0]["bow"] not in ("open", "0.0"):
            path = paths[best[0]["bow"]]
            name = gap["animal"].split("_", 1)[1] + " / " + gap["view"].replace("_", " ")
            if best[0]["passes"] and winners(rows, "different_pixels") == [rows[-1]]:
                good_examples.append(("Passes the two-pixel check", arc, path, name))
            elif not any(r["passes"] for r in rows):
                poor_examples.append(("Similar bend, misses outline", arc, path, name))
    if pixels:
        raise ValueError("Saved pixel scores contain gaps missing from this evaluation")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "controls.csv", controls)
    write_csv(output / "development_scores.csv", [r for rows in groups for r in rows])
    scorers = ["different_pixels", "direct_curve"] + [f"{m}_seed_{s}" for m in ("pixel", "curve") for s in SEEDS]
    write_csv(output / "summary.csv", [summarize(groups, scorer) for scorer in scorers])
    _, _, ref, paths = next(case for case in control_cases() if case[:2] == (40, -1))
    examples = [("Only the endpoints overlap", ref, paths["nearby"], "Synthetic control")]
    for category in (good_examples, poor_examples):
        if category:
            shown_animals = {e[3].split(" / ")[0] for e in examples}
            options = [e for e in category if e[3].split(" / ")[0] not in shown_animals] or category
            examples.append(options[len(options) // 2])
    example_figure(paths["opposite"], examples, output / "examples.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--step3", type=Path, default=ROOT / "outputs/curved_connections")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/local_curve_vsa")
    args = parser.parse_args()
    run(args.benchmark, args.step3, args.output)
