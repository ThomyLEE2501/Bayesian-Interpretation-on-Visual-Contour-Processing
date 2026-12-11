"""Compare dark and bright uniform backgrounds on the same development portraits."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from contour_models.local_curve_vsa import LocalCurveVSA
from . import edge_chain_choices as choices
from . import matched_chain_scores as matched
from .grayscale_fields import composite
from .make_outline_benchmark import ROOT, SOURCES, as_bytes, screen as screen_outline, write_csv
from .make_animal_face_stimuli import display_bins, prepare_face
from .run_curved_connections import predict_paths
from .run_stripe_interruptions import measure, predict


FACES = ("09_platypus", "06_pelican", "05_capybara", "03_cat")
CONDITIONS = ("dark", "bright")
OFFSET = 40


def build_images(sources, output):
    stimuli = output / "stimuli/development"
    answers = output / "answers"
    stimuli.mkdir(parents=True, exist_ok=True)
    answers.mkdir(exist_ok=True)
    manifest, outlines, panels = [], [], []
    for animal in FACES:
        face, alpha = np.moveaxis(np.asarray(prepare_face(sources / f"{animal}.png")), -1, 0)
        mean = float(np.average(face, weights=alpha))
        coverage = alpha / 255.
        mask = coverage >= .5
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = max(contours, key=cv2.contourArea)[:, 0, ::-1]
        reference = np.zeros_like(mask)
        reference[tuple(outline.T)] = True
        Image.fromarray(mask).save(answers / f"{animal}_silhouette.png")
        for condition, offset in zip(CONDITIONS, (-OFFSET, OFFSET)):
            level = round(mean + offset)
            field = np.full_like(face, level)
            pre = as_bytes(composite(field, face, coverage))
            image = display_bins(pre, 128, 0)
            background = display_bins(field, 128, 0)
            expected_tone = 64 if condition == "dark" else 192
            if background[0, 0] != expected_tone or not np.array_equal(np.unique(image), [64, 192]):
                raise ValueError(f"{animal}/{condition} did not yield the intended two-tone image")
            file = stimuli / f"{animal}_{condition}.png"
            Image.fromarray(image).save(file)
            meta = dict(animal=animal, view=condition, face_mean=mean, pre_background=level,
                        displayed_background=expected_tone)
            manifest.append(dict(file=file.relative_to(output).as_posix(), split="development", **meta))
            edges, with_stripes, _, stops, angle, _ = predict(image)
            gaps, paths = predict_paths(image)
            if not all(np.array_equal(edges, other) for other in (with_stripes, *paths.values())):
                raise ValueError("Stripe controls did not reproduce the edge-only guesses")
            flat = ndimage.maximum_filter(image, 3) == ndimage.minimum_filter(image, 3)
            visibility, _, _, dark_lost = screen_outline(outline, mask, pre, image, background, 0)
            lost = np.zeros_like(mask)
            lost[tuple(outline[dark_lost].T)] = True
            stats = measure(edges, reference, flat & reference, lost)
            outlines.append(dict(**meta, stripe_fit=angle is not None, stripe_stops=len(stops),
                                 stripe_gaps=len(gaps), quantization_losses=visibility["lost_samples"],
                                 coverage=stats["covered"]/stats["outline"], **stats))
            panels.append(image)
    write_csv(answers / "manifest.csv", manifest)
    write_csv(output / "outline_scores.csv", outlines)
    plot_faces(panels, outlines, output / "uniform_backgrounds.png")


def plot_faces(images, rows, output):
    fig, axes = plt.subplots(len(FACES), 2, figsize=(6.2, 2.45*len(FACES)), layout="constrained")
    for ax, image, row in zip(axes.flat, images, rows, strict=True):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"{row['view'].title()} uniform background", fontsize=10)
        animal = row["animal"].split("_", 1)[1].title()
        ax.set_xlabel(f"{animal} mean {row['face_mean']:.1f}  |  Background {row['pre_background']}"
                      f" → {row['displayed_background']}\nOutline coverage at 2 px {row['coverage']:.0%}",
                      fontsize=8)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def trial_sites(records):
    """Keep paired disk locations first, then additional nonoverlapping locations."""
    by_face = defaultdict(lambda: {view: {} for view in CONDITIONS})
    for record in records:
        trial, _, truth, _ = record
        site = (*trial["center"], trial["radius"])
        by_face[truth["animal"]][truth["view"]].setdefault(site, record)

    def separated(site, selected):
        x, y, radius = site
        return all((x-cx)**2+(y-cy)**2 >= (radius+other)**2 for cx, cy, other in selected)

    saved = []
    for by_view in by_face.values():
        dark, bright = (by_view[name] for name in CONDITIONS)
        shared = []
        for site in dark:
            if site in bright and separated(site, shared):
                shared.append(site)
                saved.extend((dark[site], bright[site]))
        for available in by_view.values():
            selected = shared.copy()
            for site, record in available.items():
                if separated(site, selected):
                    selected.append(site)
                    saved.append(record)
    return saved


def run_joins(output):
    model = LocalCurveVSA(seed=0)
    trials = choices.screen(output / "stimuli/development", model, np.random.default_rng(32))
    qualified, audit = choices.select_portraits(output, trials, np.random.default_rng(33),
                                               retain_nonoverlapping=False)
    records = trial_sites(qualified)
    retained = defaultdict(int)
    for _, _, truth, _ in records:
        retained[truth["source"]] += 1
    for row in audit:
        row["retained"] = retained[row["source"]]
    write_csv(output / "join_screening.csv", audit)

    scores = matched.MatchedScores()
    public, keys, all_matched, results, masked = [], [], [], [], {}
    for index, (trial, baseline, truth, image) in enumerate(records, start=1):
        trial = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in trial.items() if k != "file"}
        trial["id"] = f"trial_{index:03d}"
        public.append(trial)
        puzzle = image.copy()
        cv2.circle(puzzle, tuple(trial["center"]), trial["radius"], 128, -1)
        masked[trial["id"]] = puzzle
        predictions = matched.predict_trial(trial, puzzle, scores)
        all_matched.extend(predictions)
        ordered = {r["scorer"]: r["choice"] for r in predictions if r["order"] == "ordered"}
        correct = truth["correct"]
        path, _ = choices.bridge(np.asarray(trial["anchor"]), np.asarray(trial[correct]))
        error, passes = choices.grade_path(path, truth["arc"])
        keys.append(dict(id=trial["id"], **truth))
        results.append(dict(id=trial["id"], animal=truth["animal"], view=truth["view"],
                            x=trial["center"][0], y=trial["center"][1], radius=trial["radius"], correct=correct,
                            originally_flat=truth["originally_flat"], correct_target_error=error,
                            correct_target_passes=passes, **{m: baseline[m] for m in choices.METHODS}, **ordered))
    choices.write_jsonl(output / "trials.jsonl", public)
    choices.write_jsonl(output / "answers/trials.jsonl", keys)
    np.savez_compressed(output / "images.npz", **masked)
    if records:
        write_csv(output / "matched_scores.csv", all_matched)
        write_results(results, output)


def write_results(rows, output):
    methods = (*choices.METHODS, *matched.SCORERS)
    site_key = ("animal", "x", "y", "radius")
    by_site = defaultdict(set)
    for row in rows:
        by_site[tuple(row[k] for k in site_key)].add(row["view"])
    for row in rows:
        row["paired_site"] = len(by_site[tuple(row[k] for k in site_key)]) == len(CONDITIONS)
    write_csv(output / "join_trials.csv", rows)
    summary = []
    for scope in ("all", "paired sites"):
        for condition in CONDITIONS:
            subset = [r for r in rows if r["view"] == condition and (scope == "all" or r["paired_site"])]
            row = dict(scope=scope, view=condition, trials=len(subset),
                       correct_target_passes=sum(r["correct_target_passes"] for r in subset))
            for method in methods:
                row[f"{method}_correct"] = sum(r[method] == r["correct"] for r in subset)
                row[f"{method}_ties"] = sum(r[method] == "tie" for r in subset)
            summary.append(row)
    write_csv(output / "join_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", default=SOURCES, type=Path)
    parser.add_argument("--output", default=ROOT / "outputs/uniform_backgrounds", type=Path)
    args = parser.parse_args()
    build_images(args.sources, args.output)
    run_joins(args.output)
