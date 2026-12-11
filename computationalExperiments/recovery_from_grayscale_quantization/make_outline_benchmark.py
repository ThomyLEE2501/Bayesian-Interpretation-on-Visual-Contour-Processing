"""Build and screen the four-view, two-tone animal outline benchmark."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .grayscale_fields import Gradient, composite
from .make_animal_face_stimuli import display_bins, prepare_face


ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "assets" / "grayscale_images" / "grayscale_animal_faces" / "source_originals"
DEFAULT_OUTPUT = ROOT / "outputs" / "animal_outline_benchmark_wide_dark"
VIEWS = ("plain", "stripes", "wide_dark", "rotated")
# Preserve the established split and start with each previously accepted stripe pattern.
# Newly qualifying portraits belong in reserve.
DEVELOPMENT = ("09_platypus", "07_snake", "06_pelican", "05_capybara", "03_cat", "08_rooster")
CHECK = ("01_cow", "02_dog")
PREVIOUS_PATTERN = {"03_cat": 4, "08_rooster": 3, "04_frog": 1}
# Entries give stripe angle (degrees), center phase (cycles), half-period and amplitude.
SETTINGS = [(60, .25, .11, 30), (60, .25, .11, 48),
            (60, .375, .08, 48), (35, .125, .065, 56)]
BASELINE = 160
SPAN = 16
MIN_RUN = 6
MIN_CONTRAST = 8
MAX_CUE_DISTANCE = 10  # ordered outline samples to the nearest interrupted stripe


def background(view, settings, x, y):
    angle, phase, width, amplitude = settings
    if view == "plain":
        return Gradient().values(x, y, BASELINE), {}
    if view == "rotated":
        angle += 90
    field = Gradient("periodic", np.deg2rad(angle), SPAN, width, phase, amplitude)
    values = field.values(x, y, BASELINE)
    if view == "wide_dark":
        values = 255 - values
    return values, dict(angle=angle, phase=phase, half_period=width, amplitude=amplitude,
                        ramp_span=SPAN, background_negative=view == "wide_dark")


def edge_distance(image):
    # Distance to a pixel with a different gray level in its four-neighborhood.
    cross = ndimage.generate_binary_structure(2, 1)
    edge = ndimage.maximum_filter(image, footprint=cross) != ndimage.minimum_filter(image, footprint=cross)
    if not edge.any():
        return np.full(image.shape, np.inf)
    return ndimage.distance_transform_edt(~edge)


def closed_runs(active):
    """Contiguous true intervals, joining intervals that cross the start of the outline."""
    if active.all():
        return [np.arange(len(active))]
    starts = np.flatnonzero(active & ~np.roll(active, 1))
    runs = []
    for start in starts:
        length = 1
        while active[(start + length) % len(active)]:
            length += 1
        runs.append((start + np.arange(length)) % len(active))
    return runs


def stripe_stops(outline, mask, scene_distance, field_distance, angle):
    """Follow an expected stripe edge outside and then inside the silhouette."""
    radians = np.deg2rad(angle)
    tangent = np.array([np.sin(radians), np.cos(radians)])  # row, column
    along = np.array([3, 5, 7])
    stops = np.zeros(len(outline), dtype=bool)
    for direction in (-1, 1):
        offset = np.rint(direction * along[:, None] * tangent).astype(int)
        outside = outline[:, None, :] + offset
        inside = outline[:, None, :] - offset
        # Portraits have at least an eight-pixel margin after prepare_face.
        oy, ox = outside.transpose(2, 0, 1)
        iy, ix = inside.transpose(2, 0, 1)
        outside_stripe = ~mask[oy, ox] & (field_distance[oy, ox] <= 1) & (scene_distance[oy, ox] <= 1)
        interrupted = mask[iy, ix] & (field_distance[iy, ix] <= 1) & (scene_distance[iy, ix] > 1)
        stops |= outside_stripe.all(axis=1) & interrupted.all(axis=1)
    return stops


def screen(outline, mask, pre, puzzle, field_bins, angle):
    y, x = outline.T
    # A flat 3x3 patch cannot contain a visible edge across the true outline.
    flat = (ndimage.maximum_filter(puzzle, 3) == ndimage.minimum_filter(puzzle, 3))[y, x]
    contrast = np.zeros(len(y), dtype=int)
    for dy, dx in ((-1, 0), (1, 0), (0, 1), (0, -1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        outside = ~mask[y + dy, x + dx]
        change = np.abs(pre[y, x].astype(int) - pre[y + dy, x + dx])
        contrast = np.maximum(contrast, np.where(outside, change, 0))
    lost = flat & (contrast >= MIN_CONTRAST)
    dark_lost = lost & (puzzle[y, x] == 64) & (field_bins[y, x] == 64)
    stops = stripe_stops(outline, mask, edge_distance(puzzle), edge_distance(field_bins), angle)
    # Suppress duplicate detections at the same interruption in the audit overlay.
    kept = []
    for i in np.flatnonzero(stops):
        if all(np.linalg.norm(outline[i] - outline[j]) >= 8 for j in kept):
            kept.append(i)
    near_cue = np.zeros(len(y), dtype=bool)
    for shift in range(-MAX_CUE_DISTANCE, MAX_CUE_DISTANCE + 1):
        near_cue |= np.roll(stops, shift)
    runs = [r for r in closed_runs(lost) if near_cue[r].any() and len(r) >= MIN_RUN]
    marked = np.concatenate(runs) if runs else np.empty(0, dtype=int)
    longest = max((len(r) for r in runs), default=0)
    metrics = dict(outline_samples=len(y), flat_samples=int(flat.sum()), lost_samples=int(lost.sum()),
                   dark_lost_samples=int(dark_lost.sum()), exterior_dark_fraction=float((puzzle[~mask] == 64).mean()),
                   supported_runs=len(runs), longest_supported_run=longest, separated_stops=len(kept),
                   passed=bool(longest and len(kept) >= 2))
    return metrics, marked, kept, dark_lost


def as_bytes(values):
    return np.rint(values).clip(0, 255).astype(np.uint8)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sheet(rows, headings, path):
    width, height = 144, 150
    image = Image.new("RGB", (100 + width * len(headings), 32 + height * len(rows)), "white")
    draw = ImageDraw.Draw(image)
    for col, title in enumerate(headings):
        draw.text((102 + width * col, 8), title, fill="black")
    for i, (name, panels) in enumerate(rows):
        top = 30 + height * i
        draw.text((5, top + 55), name, fill="black")
        for col, panel in enumerate(panels):
            image.paste(panel, (102 + width * col, top))
    image.save(path)


def make_set(source):
    pixels = np.asarray(prepare_face(source))
    face, alpha = pixels[:, :, 0], pixels[:, :, 1] / 255.
    mask = alpha >= .5
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)[:, 0, ::-1]
    axis = (np.arange(len(face)) + .5) / len(face)
    x, y = np.meshgrid(axis, axis)
    attempts = []
    first = PREVIOUS_PATTERN.get(source.stem, 2)
    patterns = list(range(first, len(SETTINGS) + 1)) + list(range(1, first))
    for attempt, pattern in enumerate(patterns, start=1):
        settings = SETTINGS[pattern - 1]
        panels, overlays, settings_rows = [], [], []
        passing = True
        for view in VIEWS:
            field, params = background(view, settings, x, y)
            pre = as_bytes(composite(field, face, alpha))
            puzzle = display_bins(pre, 128, 0)
            if not np.array_equal(np.unique(puzzle), [64, 192]):
                raise ValueError(f"{source.stem}/{view} did not contain exactly two tones")
            panel = Image.fromarray(puzzle)
            panels.append(panel)
            row = dict(animal=source.stem, attempt=attempt, pattern=pattern, view=view,
                       baseline=BASELINE, **params)
            settings_rows.append(row)
            if view == "plain":
                continue
            metrics, marked, stops, dark_lost = screen(outline, mask, pre, puzzle,
                                            display_bins(as_bytes(field), 128, 0), params["angle"])
            if view == "wide_dark":
                lost_in_wide_dark = np.zeros_like(mask)
                lost_in_wide_dark[tuple(outline[dark_lost].T)] = True
            attempts.append({**row, **metrics})
            passing &= metrics["passed"]
            overlay = panel.convert("RGB")
            pen = ImageDraw.Draw(overlay)
            for yy, xx in outline[marked]:
                pen.point((int(xx), int(yy)), fill="#ff4040")
            for yy, xx in outline[stops]:
                pen.ellipse((xx-2, yy-2, xx+2, yy+2), outline="#00dfff")
            overlays.append(overlay)
        if passing:
            return (panels, overlays, settings_rows, mask, lost_in_wide_dark), attempts
    return None, attempts


def build(sources, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use an empty output directory for a fresh benchmark: {output}")
    output.mkdir(parents=True, exist_ok=True)
    answers = output / "answers"
    answers.mkdir()
    stimuli = output / "stimuli"
    stimuli.mkdir()
    accepted, attempts = {}, []
    for source in sorted(sources.glob("*.png")):
        result, records = make_set(source)
        attempts.extend(records)
        if result is not None:
            accepted[source.stem] = result
    if not attempts:
        raise ValueError(f"No source PNGs found in {sources}")
    write_csv(answers / "screening.csv", attempts)
    rng = np.random.default_rng(1130)
    names = [n for n in (*DEVELOPMENT, *CHECK) if n in accepted]
    names.extend(sorted(set(accepted) - set(names)))
    split = {n: "development" if n in DEVELOPMENT else "check" if n in CHECK else "reserve" for n in names}
    manifest, puzzles, audit, focus = [], [], [], []
    codes = iter(rng.permutation(np.arange(1, 1 + len(names) * len(VIEWS))))
    for name in names:
        panels, overlays, rows, mask, lost_in_wide_dark = accepted[name]
        Image.fromarray(mask).save(answers / f"{name}_silhouette.png")
        Image.fromarray(lost_in_wide_dark).save(answers / f"{name}_wide_dark_lost.png")
        puzzles.append((f"{name}\n{split[name]}", panels))
        audit.append((f"{name}\n{split[name]}", overlays))
        if name in ("09_platypus", "07_snake", "01_cow"):
            focus.append((name.split("_", 1)[1].title(), panels[1:3]))
        for row, panel in zip(rows, panels):
            filename = f"image_{next(codes):03}.png"
            dest = stimuli / split[name]
            dest.mkdir(exist_ok=True)
            panel.save(dest / filename)
            manifest.append(dict(file=f"stimuli/{split[name]}/{filename}", split=split[name], **row))
    if manifest:
        write_csv(answers / "manifest.csv", manifest)
        sheet(puzzles, ["Plain", "Original stripes", "Wide dark stripes", "Rotated stripes"], output / "puzzles.png")
        sheet(audit, ["Original stripes", "Wide dark stripes", "Rotated stripes"], answers / "screening.png")
        if focus:
            sheet(focus, ["Original stripes", "Wide dark stripes"], output / "stripe_comparison.png")
    return split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(build(args.sources, args.output))
