"""Screen natural losses on uniform backgrounds. Never erase pixels to create a trial."""
from collections import Counter
from itertools import product

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .edge_chain_choices import bridge, similar_options, walk, write_jsonl
from .grayscale_fields import composite
from .make_animal_face_stimuli import prepare_face
from .make_outline_benchmark import (DEVELOPMENT, MIN_CONTRAST, MIN_RUN, SOURCES, as_bytes,
                                     closed_runs, write_csv)
from .step5_resonator import save_json


# Inspect the original two-tone cutoff first, then four additional cutoffs.
CUTOFFS = (128, 104, 152, 80, 176)


def missing_arcs(outline, mask, before, image):
    """One gap per maximal flat interval containing a sustained pre-existing edge."""
    x, y = outline.T
    flat = (ndimage.maximum_filter(image, 3) == ndimage.minimum_filter(image, 3))[y, x]
    contrast = np.zeros(len(x), dtype=int)
    for dx, dy in product(range(-1, 2), repeat=2):
        exterior = ~mask[y + dy, x + dx]
        change = abs(before[y, x].astype(int) - before[y + dy, x + dx])
        contrast = np.maximum(contrast, np.where(exterior, change, 0))
    lost = flat & (contrast >= MIN_CONTRAST)
    for gap in closed_runs(flat):
        # Short interruptions in original contrast do not create visible flanks.
        if len(gap) == len(outline):
            longest = max((len(r) for r in closed_runs(lost)), default=0)
        else:
            # Count consecutive True values without treating either end as adjacent.
            transitions = np.flatnonzero(np.diff(np.r_[False, lost[gap], False]))
            longest = max(transitions[1::2] - transitions[::2], default=0)
        if longest >= MIN_RUN:
            yield gap, int(longest)


def visible_chains(image):
    """Sample both directions on actual OpenCV borders, including dark backgrounds."""
    foreground = (image != image[0, 0]).astype(np.uint8)
    contours, _ = cv2.findContours(foreground, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    chains = []
    for contour in contours:
        points = contour[:, 0, :]
        if len(points) < 7:
            continue
        # A closed border can turn onto an interior feature. Supply a local
        # segment on it, never the missing silhouette points.
        step = np.arange(min(19, len(points)))
        for sign in (1, -1):
            chains.extend(points[(np.arange(len(points))[:, None] + sign * step) % len(points)])
    return chains


def select_join(outline, gap, chains, samples, near):
    """Use truth only to set the task. No candidate scores or pass flags enter selection."""
    if len(gap) + 2 >= len(outline) or not chains:
        return "missing_flanks", None
    tips = samples[:, 0]

    def flank(index, sign):
        adjacent = outline[(index + sign * np.arange(8)) % len(outline)]
        eligible = np.flatnonzero((np.linalg.norm(tips - adjacent[0], axis=1) <= 1.5) &
                                  ((near <= 2).sum(axis=1) >= 6))
        if not len(eligible):
            return None
        # Resolve possible trace directions against the visible side of this flank.
        difference = samples[eligible] - walk(adjacent, np.arange(7))
        return chains[eligible[np.linalg.norm(difference, axis=-1).sum(axis=1).argmin()]]

    left, right = flank(gap[0]-1, -1), flank(gap[-1]+1, 1)
    if left is None or right is None:
        return "missing_flanks", None
    true_join = bridge(left, right)
    if true_join is None:
        return "outside_curve_limits", None
    # Keep the previous distractor and local matching criteria. Check both
    # directions around the missing arc so the contour's trace order is immaterial.
    bad = (near[:, 0] >= 3) & ((near <= 2).sum(axis=1) <= 1)
    alternatives = []
    for anchor, target in ((left, right), (right, left)):
        geometry = bridge(anchor, target)[1]
        lengths = np.linalg.norm(tips - anchor[0], axis=1)
        separated = np.linalg.norm(tips - target[0], axis=1) >= 4
        for j in np.flatnonzero(bad & separated & (abs(lengths - geometry[0]) <= 5)):
            other = bridge(anchor, chains[j])
            if other is not None and similar_options(geometry, other[1]):
                difference = np.linalg.norm((geometry - other[1]) / [5, 25, 25])
                alternatives.append((difference, anchor, target, chains[j]))
    if not alternatives:
        return "no_matched_distractor", None
    return "eligible", min(alternatives, key=lambda row: row[0])[1:]


def prepare(output, sources=SOURCES):
    rng = np.random.default_rng(621)
    audit, scenes, data, used = [], [], [], set()
    for animal in DEVELOPMENT:
        face, alpha = np.asarray(prepare_face(sources / f"{animal}.png")).transpose(2, 0, 1)
        mask = alpha >= 128
        contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = max(contours, key=cv2.contourArea)[:, 0, :]
        tree = cKDTree(outline)
        for cutoff, shift in product(CUTOFFS, (32, -32)):
            level = cutoff + shift
            before = as_bytes(composite(np.full_like(face, level), face, alpha / 255.))
            image = np.where(before >= cutoff, 192, 64).astype(np.uint8)
            meta = dict(animal=animal, view="plain", cutoff=cutoff, background=level)
            gaps = list(missing_arcs(outline, mask, before, image))
            scenes.append(dict(**meta, gaps=len(gaps)))
            if not gaps:
                continue
            chains = visible_chains(image)
            samples = np.array([walk(c, np.arange(7)) for c in chains])
            near = tree.query(samples)[0] if chains else None
            for gap, longest in gaps:
                status, join = select_join(outline, gap, chains, samples, near)
                key = (animal, int(gap[0]), int(gap[-1]))
                if join and key in used:
                    status = "repeated_interval"
                row = dict(**meta, start=key[1], end=key[2], flat=len(gap), lost=longest, status=status)
                audit.append(row)
                if status != "eligible":
                    continue
                used.add(key)
                # The grading arc includes the two visible flanks and the full
                # invisible stretch, even where contrast dropped below eight.
                indices = np.r_[gap[0]-1, gap, gap[-1]+1] % len(outline)
                data.append((row, join, outline[indices], image))
    trials, keys, images = [], [], {}
    for number, j in enumerate(rng.permutation(len(data)), 1):
        row, (anchor, target, other), arc, image = data[j]
        label = "AB"[rng.integers(2)]
        i = f"natural_{number:03d}"
        row["id"] = i
        a, b = (target, other) if label == "A" else (other, target)
        trials.append(dict(id=i, anchor=anchor.tolist(), A=a.tolist(), B=b.tolist()))
        keys.append(dict(**row, correct=label, arc=arc.tolist()))
        images[i] = image
    write_csv(output / "scenes.csv", scenes)
    write_csv(output / "screening.csv", audit)
    write_jsonl(output / "trials.jsonl", trials)
    write_jsonl(output / "answers.jsonl", keys)
    np.savez_compressed(output / "images.npz", **images)
    save_json(output / "screening.json", dict(scenes=len(scenes), gaps=len(audit),
              status=Counter(row["status"] for row in audit), by_animal=Counter(k["animal"] for k in keys),
              by_cutoff=Counter(k["cutoff"] for k in keys), masked=0))
