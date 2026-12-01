"""Score equal-length repairs at matched locations in two striped views."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from contour_models.vsa_inference import PixelVSA
from .make_outline_benchmark import DEFAULT_OUTPUT, MIN_RUN, closed_runs, write_csv


def load_pixels(path):
    with Image.open(path) as image:
        return np.array(image)


def paired_repairs(folder, animal, views):
    answers = folder / "answers"
    mask = load_pixels(answers / f"{animal}_silhouette.png").astype("uint8")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)[:, 0, ::-1]
    truth = np.zeros_like(mask, dtype=bool)
    truth[tuple(outline.T)] = True
    hidden = load_pixels(answers / f"{animal}_wide_dark_lost.png")[tuple(outline.T)]
    bases = {}
    for view, filename in views.items():
        puzzle = load_pixels(folder / filename)
        has_edge = ndimage.maximum_filter(puzzle, 3) != ndimage.minimum_filter(puzzle, 3)
        bases[view] = truth & has_edge
    for run in closed_runs(hidden):
        if len(run) < MIN_RUN:
            continue
        start = (len(run) - MIN_RUN) // 2
        arc = outline[run[start:start + MIN_RUN]]
        if len(np.unique(arc, axis=0)) != MIN_RUN:
            continue
        # Fixed search order. Choose an equal-ink displaced copy using geometry alone.
        for offset in ((-4, 0), (4, 0), (0, -4), (0, 4)):
            foil = arc + offset
            if not np.any(truth[tuple(foil.T)]):
                break
        else:
            continue
        for view, base in bases.items():
            correct = base.copy()
            correct[tuple(arc.T)] = True
            wrong = base.copy()
            wrong[tuple(arc.T)] = False
            wrong[tuple(foil.T)] = True
            meta = dict(animal=animal, start_index=int(run[start]), view=view, added_pixels=MIN_RUN,
                        shift_y=offset[0], shift_x=offset[1], gap_samples=len(run))
            # Each candidate contains exactly the same number of ink pixels.
            assert correct.sum() == wrong.sum()
            yield meta, np.stack((correct, wrong)).astype(np.float32) - truth


def run(folder):
    with (folder / "answers" / "manifest.csv").open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    cases = []
    for animal in ("09_platypus", "01_cow", "07_snake"):
        views = {r["view"]: r["file"] for r in manifest if r["animal"] == animal
                 and r["view"] in ("stripes", "wide_dark")}
        if len(views) == 2:
            cases.extend(paired_repairs(folder, animal, views))
    if not cases:
        raise ValueError("No eligible paired repairs")
    # PixelVSA.encode is linear, so encoding the difference equals subtracting the two codes.
    differences = np.stack([d for _, d in cases])
    exact = np.square(differences).sum(axis=(-2, -1))
    rows = []
    for seed in range(8):
        scorer = PixelVSA(differences.shape[-2:], dim=512, seed=seed)
        errors = np.square(scorer.encode(differences)).sum(axis=-1)
        for i, (meta, _) in enumerate(cases):
            rows.append(dict(**meta, seed=seed, correct_error=float(errors[i, 0]),
                             displaced_error=float(errors[i, 1]),
                             advantage=float(errors[i, 1] - errors[i, 0]),
                             exact_pixel_advantage=int(exact[i, 1] - exact[i, 0])))
    write_csv(folder / "answers" / "vsa_repair_scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().benchmark)
