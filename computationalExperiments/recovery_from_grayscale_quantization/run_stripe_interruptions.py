"""Step 2. Compare image-only boundary guesses on the development portraits."""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from .make_outline_benchmark import DEFAULT_OUTPUT, ROOT, write_csv


BUDGET = 128
TOLERANCE = 2


def fit_stripes(dark):
    """Fit parallel bands to the outer four pixels, without access to animal identity."""
    border = np.ones(dark.shape, dtype=bool)
    border[4:-4, 4:-4] = False
    y, x = np.nonzero(border)
    values = dark[border].astype(float)
    if np.unique(values).size < 2:
        return None
    best_error = np.inf
    for angle in range(180):
        radians = np.deg2rad(angle)
        normal = np.array([-np.sin(radians), np.cos(radians)])  # x, y
        projected = x * normal[0] + y * normal[1]
        origin = np.floor(projected.min())
        bins = np.rint((projected - origin) * 2).astype(int)
        counts = np.bincount(bins)
        totals = np.bincount(bins, weights=values)
        # A stripe extends along its entire length. Points in the same half-pixel
        # bin across the bands should have the same tone on opposite image borders.
        error = np.minimum(totals, counts - totals).sum()
        if error < best_error:
            best_error = error
            used = counts > 0
            profile = np.interp(np.arange(len(counts)), np.flatnonzero(used), totals[used] / counts[used])
            best = angle, normal, origin, profile
    angle, normal, origin, profile = best
    dark_band = ndimage.median_filter(profile, size=3) >= .5
    changes = np.flatnonzero(dark_band[1:] != dark_band[:-1])
    if len(changes) < 3 or best_error > .05 * len(values):
        return None
    offsets = origin + (changes + .5) / 2
    period = float(np.median(offsets[2:] - offsets[:-2]))
    return angle, normal, offsets, dark_band[changes], period


def trace_interruptions(dark, fit):
    """Trace each predicted stripe edge from both image borders to its first interruption."""
    stops, pairs = [], []
    if fit is None:
        return stops, pairs
    angle, normal, offsets, left_dark, period = fit
    tangent = np.array([normal[1], -normal[0]])
    extent = int(np.ceil(np.hypot(*dark.shape)))
    steps = np.arange(-extent, extent + 1)
    previous = {}
    size_xy = np.array(dark.shape[::-1])
    for offset, polarity in zip(offsets, left_dark):
        line = offset * normal + steps[:, None] * tangent
        inside = ((line >= 2.5) & (line < size_xy - 2.5)).all(axis=1)
        line = line[inside]
        lo = np.rint(line - 2 * normal).astype(int)
        hi = np.rint(line + 2 * normal).astype(int)
        follows_stripe = (dark[lo[:, 1], lo[:, 0]] == polarity) & (dark[hi[:, 1], hi[:, 0]] != polarity)
        current = {}
        for side in (1, -1):
            match = follows_stripe[::side].astype(int)
            if len(match) < 8 or not match[:4].all():
                continue
            absent = np.flatnonzero(np.convolve(match, np.ones(3, dtype=int), mode="valid") == 0)
            if not len(absent):
                continue
            point = np.rint(line[::side][absent[0]]).astype(int)
            current[side] = point
            xy = tuple(map(int, point))
            stops.append(xy)
            # Connect stops on immediately neighboring stripe edges approached from
            # the same end. A distance cap limits guesses across unrelated parts.
            if side in previous and np.linalg.norm(previous[side] - point) <= 1.5 * period:
                pairs.append((tuple(map(int, previous[side])), xy, side))
        previous = current
    return stops, pairs


def interruption_map(dark):
    fit = fit_stripes(dark)
    stops, pairs = trace_interruptions(dark, fit)
    votes = np.zeros(dark.shape, np.float32)
    for start, end, _ in pairs:
        cv2.line(votes, start, end, 1., 1)
    for x, y in stops:
        votes[y, x] = 2.
    return votes, stops, fit[0] if fit else None, fit[-1] if fit else None


def choose_points(scores, capacity, tie_break, initial=None):
    """Rank positive candidates and spread the guesses; fill remaining slots in score order."""
    selected = np.zeros(scores.shape, dtype=bool) if initial is None else initial.copy()
    count = int(selected.sum())
    blocked = ndimage.maximum_filter(selected, size=5)
    y, x = np.nonzero((scores > 0) & ~selected)
    order = np.lexsort((tie_break[y, x], -scores[y, x]))
    for spaced in (True, False):
        for i in order:
            if count >= capacity:
                return selected
            row, col = y[i], x[i]
            if selected[row, col] or (spaced and blocked[row, col]):
                continue
            selected[row, col] = True
            count += 1
            blocked[max(0, row-2):row+3, max(0, col-2):col+3] = True
    return selected


def predict(image):
    """The only inference input is the anonymous two-tone puzzle."""
    values = np.unique(image)
    if len(values) != 2:
        raise ValueError("Expected an image with two gray levels")
    dark = image == values[0]
    binary = dark.astype(float)
    edges = np.hypot(ndimage.sobel(binary, axis=0), ndimage.sobel(binary, axis=1))
    tie_break = np.random.default_rng(2026).random(image.shape)
    original = choose_points(edges, BUDGET, tie_break)
    votes, stops, angle, period = interruption_map(dark)
    capacity = int(original.sum())
    cue = choose_points(votes, capacity // 2, tie_break)
    combined = choose_points(edges, capacity, tie_break, initial=cue)
    assert original.sum() == combined.sum()
    return original, combined, cue, stops, angle, period


def measure(points, reference, flat, dark_lost):
    nearby = ndimage.distance_transform_edt(~points) <= TOLERANCE
    off_outline = ndimage.distance_transform_edt(~reference) > TOLERANCE
    return dict(guesses=int(points.sum()), off_outline=int((points & off_outline).sum()),
                outline=int(reference.sum()), covered=int((reference & nearby).sum()),
                flat=int(flat.sum()), flat_covered=int((flat & nearby).sum()),
                dark_lost=int(dark_lost.sum()), dark_lost_covered=int((dark_lost & nearby).sum()))


def plot_examples(examples, path):
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.9), layout="constrained")
    for axrow, (_, name, view, image, outline, original, combined, cue, stops) in zip(axes, examples):
        ref_y, ref_x = np.nonzero(outline)
        close = ndimage.distance_transform_edt(~outline) <= TOLERANCE
        for ax in axrow:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
        axrow[0].plot(ref_x, ref_y, ".", color="cyan", ms=1.2)
        axrow[0].set_ylabel(name.split("_", 1)[-1].title() + "\n" + view.replace("_", " "))
        cy, cx = np.nonzero(cue)
        axrow[1].scatter(cx, cy, s=5, c="gold")
        if stops:
            axrow[1].scatter(*np.array(stops).T, s=14, facecolors="none", edgecolors="deepskyblue", linewidths=.8)
        for ax, points in zip(axrow[2:], (original, combined)):
            for correct, color in ((True, "#18dca1"), (False, "#ff8b4b")):
                y, x = np.nonzero(points & (close == correct))
                ax.scatter(x, y, s=5, c=color)
    for ax, title in zip(axes[0], ("Reference outline", "Stripe stops and guesses", "Edges only", "Edges + interruptions")):
        ax.set_title(title, fontsize=11)
    fig.supxlabel("Blue rings: detected stops    Gold: guesses from stops    Green: within 2 pixels of outline    Orange: farther away", fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(benchmark, output):
    # Finish all predictions before opening the manifest, masks, or screening answers.
    predictions = {}
    for file in sorted((benchmark / "stimuli/development").glob("*.png")):
        image = np.asarray(Image.open(file))
        predictions[file.name] = (image, *predict(image))
    with (benchmark / "answers/manifest.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "development"]
    if not rows or {Path(r["file"]).name for r in rows} != set(predictions):
        raise ValueError("Development images and manifest disagree")
    output.mkdir(parents=True, exist_ok=True)
    results, examples, masks = [], [], {}
    for row in rows:
        animal, view = row["animal"], row["view"]
        file = Path(row["file"])
        image, original, combined, cue, stops, angle, period = predictions[file.name]
        mask = np.array(Image.open(benchmark / "answers" / f"{animal}_silhouette.png")).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        reference = np.zeros(image.shape, dtype=bool)
        xy = max(contours, key=cv2.contourArea)[:, 0, :]
        reference[xy[:, 1], xy[:, 0]] = True
        flat = reference & (ndimage.maximum_filter(image, 3) == ndimage.minimum_filter(image, 3))
        dark_lost = np.zeros_like(reference)
        if view == "wide_dark":
            dark_lost = np.array(Image.open(benchmark / "answers" / f"{animal}_wide_dark_lost.png"), dtype=bool)
        per_method = []
        for method, points in (("edges", original), ("edges_and_interruptions", combined)):
            metrics = measure(points, reference, flat, dark_lost)
            per_method.append(metrics)
            results.append(dict(animal=animal, view=view, file=file.name, method=method, **metrics,
                                angle_degrees=angle, period_pixels=period, stripe_stops=len(stops),
                                guesses_from_interruptions=int(cue.sum()) if method != "edges" else 0))
            masks[f"{file.stem}_{method}"] = points
        if view != "plain":
            delta = (per_method[1]["covered"] - per_method[0]["covered"]) / reference.sum()
            examples.append((delta, animal, view, image, reference, original, combined, cue, stops))
    write_csv(output / "per_view.csv", results)
    np.savez_compressed(output / "guesses.npz", **masks)
    ranked = sorted(examples, key=lambda case: case[0])
    plot_examples([ranked[-1], ranked[0]], output / "examples.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/stripe_interruptions")
    args = parser.parse_args()
    run(args.benchmark, args.output)
