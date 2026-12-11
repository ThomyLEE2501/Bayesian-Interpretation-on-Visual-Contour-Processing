"""Compare fixed-endpoint curved and straight continuations on development portraits."""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree

from contour_models.vsa_inference import PixelVSA
from .make_outline_benchmark import DEFAULT_OUTPUT, ROOT, write_csv
from .run_stripe_interruptions import BUDGET, TOLERANCE, choose_points, fit_stripes, measure, trace_interruptions


BOWS = (0., -.1, .1, -.2, .2)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def path_geometry(start, end, bow):
    """Signed midpoint offset as a fraction of chord length; endpoints stay fixed."""
    chord = np.subtract(end, start, dtype=float)
    perpendicular = np.array([-chord[1], chord[0]])
    t = np.linspace(0, 1, max(9, int(np.ceil(3 * np.linalg.norm(chord))) + 1))[:, None]
    path = start + t * chord + 4 * bow * t * (1 - t) * perpendicular
    tangent = unit(chord + 4 * bow * (1 - 2 * t) * perpendicular)
    return path, tangent


def picture_score(path, tangent, inward, previous, following, mismatch):
    """Contrast across the path plus agreement with independent flanking stops."""
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    # A stripe was followed in the inward direction until it disappeared.
    if normal[len(normal)//2] @ inward < 0:
        normal = -normal

    def sample(xy):
        return ndimage.map_coordinates(mismatch, xy[:, ::-1].T, order=1, mode="nearest")

    contrast = []
    for distance in (2, 4):
        probe = distance * normal[1:-1]
        inside, outside = path[1:-1] + probe, path[1:-1] - probe
        contrast.append((sample(inside) - sample(outside)).mean())
    alignment = []
    if previous is not None:
        alignment.append(tangent[0] @ unit(path[0] - previous))
    if following is not None:
        alignment.append(tangent[-1] @ unit(following - path[-1]))
    shape = .5 * (np.mean(alignment) - np.cos(np.pi / 4)) if alignment else 0.
    return float(np.mean(contrast)), float(shape)


def select(scores):
    """Open carries zero support. Keep exact ties visible in the exported scores."""
    best = max(scores.values())
    if best <= 1e-8:
        return None
    tied = [b for b, s in scores.items() if np.isclose(s, best, rtol=0, atol=1e-8)]
    if len(tied) == 1:
        return tied[0]
    # Draw the least bent of equally supported paths only if that choice is unique.
    least = [b for b in tied if abs(b) == min(map(abs, tied))]
    return least[0] if len(least) == 1 else None


def draw_connection(canvas, start, end, candidates, bow):
    if bow == 0.:
        cv2.line(canvas, start, end, 1, 1)
    elif bow is not None:
        pixels = np.rint(candidates[bow][0]).astype(np.int32)
        cv2.polylines(canvas, [pixels], False, 1, 1)


def predict_paths(image):
    dark = image == image.min()
    fit = fit_stripes(dark)
    stops, pairs = trace_interruptions(dark, fit)
    gaps = []
    if fit is not None:
        _, normal, offsets, polarity, _ = fit
        y, x = np.indices(image.shape)
        band = np.searchsorted(offsets, x * normal[0] + y * normal[1])
        expected_dark = np.logical_xor(polarity[0], band % 2)
        mismatch = (expected_dark != dark).astype(float)
        stripe_direction = np.array([normal[1], -normal[0]])
        before = {(b, s): np.array(a) for a, b, s in pairs}
        after = {(a, s): np.array(b) for a, b, s in pairs}
        for start, end, side in pairs:
            candidates, scores = {}, {}
            for bow in BOWS:
                path, tangent = path_geometry(start, end, bow)
                contrast, shape = picture_score(path, tangent, side * stripe_direction,
                                                before.get((start, side)), after.get((end, side)), mismatch)
                candidates[bow] = (path, contrast, shape)
                scores[bow] = contrast + shape
            gaps.append((start, end, candidates, select(scores)))
    edges = np.hypot(ndimage.sobel(dark.astype(float), axis=0), ndimage.sobel(dark.astype(float), axis=1))
    tie_break = np.random.default_rng(2026).random(image.shape)
    drawings = {}
    for method in ("straight", "selected"):
        votes = np.zeros(image.shape, np.float32)
        for start, end, candidates, choice in gaps:
            bow = 0. if method == "straight" else choice
            draw_connection(votes, start, end, candidates, bow)
        for x, y in stops:
            votes[y, x] = 2.
        cue = choose_points(votes, BUDGET // 2, tie_break)
        drawings[method] = choose_points(edges, BUDGET, tie_break, initial=cue)
    return gaps, drawings


def reference_arc(start, end, outline):
    """Use the shorter ordered boundary arc between the nearest reference positions."""
    indices = [np.linalg.norm(outline - p, axis=1).argmin() for p in (start, end)]
    i, j = sorted(indices)
    direct = outline[i:j+1]
    around = np.concatenate((outline[j:], outline[:i+1]))
    return min((direct, around), key=lambda a: np.linalg.norm(np.diff(a, axis=0), axis=1).sum())


def path_accuracy(path, arc):
    distance = cKDTree(arc).query(path)[0]
    reverse = cKDTree(path).query(arc)[0]
    error = .5 * (distance.mean() + reverse.mean())
    endpoints_close = distance[[0, -1]].max() <= TOLERANCE
    good = endpoints_close and min((distance <= TOLERANCE).mean(), (reverse <= TOLERANCE).mean()) >= .8
    return float(error), bool(good)


def score_reference_drawings(cases):
    """Score each supplied local drawing against the reference using the original pixel VSA."""
    if not cases:
        return []
    rows, differences = [], []
    image_shape = cases[0]["image"].shape
    for case in cases:
        arc = case["arc"]
        reference = np.zeros(image_shape, dtype=np.int8)
        reference[arc[:, 1], arc[:, 0]] = 1
        for bow in (*BOWS, None):
            drawing = np.zeros_like(reference, dtype=np.uint8)
            draw_connection(drawing, case["start"], case["end"], case["paths"], bow)
            residual = drawing.astype(np.int8) - reference
            differences.append(csr_matrix(residual.reshape(1, -1)))
            rows.append(dict(animal=case["animal"], view=case["view"], file=case["file"],
                             gap=case["gap"], bow="open" if bow is None else bow,
                             different_pixels=int(np.count_nonzero(residual))))
    differences = vstack(differences, format="csr").astype(np.float32)
    for seed in range(8):
        scorer = PixelVSA(image_shape, dim=512, seed=seed)
        # The same sum as PixelVSA.encode, skipping the many pixels where the drawings agree.
        errors = np.square(differences @ scorer.A).sum(axis=1)
        for row, error in zip(rows, errors):
            row[f"vsa_error_seed_{seed}"] = float(error)
    return rows


def examples_plot(cases, output):
    improved = [c for c in cases if c["chosen_ok"] and not c["straight_ok"]]
    worsened = [c for c in cases if c["straight_ok"] and not c["chosen_ok"] and c["choice"] is not None]
    opened = [c for c in cases if c["choice"] is None]
    shown = []
    if improved:
        shown.append(("Bend corrects straight path", max(improved, key=lambda c: c["gain"])))
    if worsened:
        shown.append(("Bend loses straight fit", min(worsened, key=lambda c: c["gain"])))
    # Highlight the longer of the two segments in the user's circled bill example.
    for case in cases:
        if (case["animal"] == "06_pelican" and case["view"] == "wide_dark"
                and {case["start"], case["end"]} == {(59, 91), (90, 104)}):
            shown.append(("Previously circled bill gap", case))
    if opened:
        shown.append(("Left open", max(opened, key=lambda c: c["base_error"])))
    if not shown:
        return
    fig, axes = plt.subplots(len(shown), 3, squeeze=False, figsize=(8, 2.55 * len(shown)), layout="constrained")
    for axs, (title, case) in zip(axes, shown):
        paths, choice, arc = case["paths"], case["choice"], case["arc"]
        chord = paths[0.][0]
        for ax in axs:
            ax.imshow(case["image"], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.scatter(*chord[[0,-1]].T, s=25, facecolors="none", edgecolors="#09b8ff", zorder=4)
            center = chord[[0,-1]].mean(axis=0)
            span = max(17, np.linalg.norm(chord[0]-chord[-1]) * .8)
            ax.set(xlim=(center[0]-span, center[0]+span), ylim=(center[1]+span, center[1]-span), xticks=[], yticks=[])
        axs[0].set_ylabel(title + "\n" + case["animal"].split("_", 1)[-1] + " / " + case["view"].replace("_", " "))
        for path, _, _ in paths.values():
            axs[0].plot(*path.T, color="#ffb600", lw=.8)
        for ax in axs[1:]:
            if choice is not None:
                ax.plot(*paths[choice][0].T, color="#ffb600", lw=2)
        axs[2].plot(*arc.T, color="#00c7a7", lw=1.4, ls="--")
    for ax, title in zip(axes[0], ("Five possible paths", "Image-based choice", "Reference arc (dashed)")):
        ax.set_title(title, fontsize=11)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def run(benchmark, output):
    predictions = {}
    for file in sorted((benchmark / "stimuli/development").glob("*.png")):
        image = np.asarray(Image.open(file))
        predictions[file.name] = (image, *predict_paths(image))
    with (benchmark / "answers/manifest.csv").open(newline="") as handle:
        views = [r for r in csv.DictReader(handle) if r["split"] == "development"]
    if not views or set(predictions) != {Path(r["file"]).name for r in views}:
        raise ValueError("Development images and manifest disagree")
    gaps_out, curves_out, views_out, cases = [], [], [], []
    for row in views:
        animal, view, filename = row["animal"], row["view"], Path(row["file"]).name
        image, gaps, drawings = predictions[filename]
        mask = np.array(Image.open(benchmark / "answers" / f"{animal}_silhouette.png"), dtype=np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = max(contours, key=cv2.contourArea)[:, 0, :]
        ref = np.zeros_like(mask, dtype=bool)
        ref[outline[:, 1], outline[:, 0]] = True
        flat = ref & (ndimage.maximum_filter(image, 3) == ndimage.minimum_filter(image, 3))
        dark_lost = np.zeros_like(ref)
        if view == "wide_dark":
            dark_lost = np.array(Image.open(benchmark / "answers" / f"{animal}_wide_dark_lost.png"), dtype=bool)
        meta = dict(animal=animal, view=view, file=filename)
        for method, drawing in drawings.items():
            views_out.append(dict(**meta, method=method, gaps=len(gaps), **measure(drawing, ref, flat, dark_lost)))
        for number, (start, end, candidates, choice) in enumerate(gaps, start=1):
            arc = reference_arc(start, end, outline)
            endpoint_error = float(cKDTree(arc).query([start, end])[0].max())
            errors, good = {}, {}
            key = dict(**meta, gap=number)
            for bow, (path, contrast, shape) in candidates.items():
                errors[bow], good[bow] = path_accuracy(path, arc)
                curves_out.append(dict(**key, bow=bow, contrast=contrast, continuity=shape,
                                       score=contrast+shape, error=errors[bow], acceptable=good[bow]))
            gaps_out.append(dict(**key, x1=start[0], y1=start[1], x2=end[0], y2=end[1],
                                 choice="open" if choice is None else choice, straight_ok=good[0.],
                                 any_ok=any(good.values()), chosen_ok=good.get(choice, False),
                                 max_endpoint_error=endpoint_error,
                                 straight_error=errors[0.], best_error=min(errors.values()),
                                 chosen_error=errors.get(choice)))
            cases.append(dict(**key, image=image, paths=candidates, choice=choice, arc=arc,
                              start=start, end=end, straight_ok=good[0.], chosen_ok=good.get(choice, False),
                              gain=errors[0.] - errors.get(choice, np.nan), base_error=errors[0.]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_gap.csv", gaps_out)
    write_csv(output / "candidates.csv", curves_out)
    write_csv(output / "per_view.csv", views_out)
    write_csv(output / "vsa_reference_scores.csv", score_reference_drawings(cases))
    examples_plot(cases, output / "examples.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/curved_connections")
    args = parser.parse_args()
    run(args.benchmark, args.output)
