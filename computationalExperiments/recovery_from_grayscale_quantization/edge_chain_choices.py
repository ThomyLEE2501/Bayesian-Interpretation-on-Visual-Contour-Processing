"""Build and replay two-choice grouping trials from visible OpenCV edge chains."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from contour_models.local_curve_vsa import LocalCurveVSA
from .make_outline_benchmark import DEFAULT_OUTPUT, ROOT, write_csv
from .run_curved_connections import path_accuracy, reference_arc
from .score_local_curves import read_rows


MIN_JOIN_LENGTH = 6
MAX_JOIN_ANGLE = 65


def direction(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def walk(points, distances):
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.column_stack([np.interp(distances, length, axis) for axis in points.T])


def grade_path(path, arc):
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    if length <= 0:
        raise ValueError("A drawn path must have positive length")
    samples = walk(path, np.linspace(0, length, max(2, int(np.ceil(length*3))+1)))
    return path_accuracy(samples, np.asarray(arc))


def visible_runs(image, center, radius):
    """Trace dark-region borders after hiding the disk, then cut away its synthetic rim."""
    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
    squared = (x-center[0])**2 + (y-center[1])**2
    dark = ((image < 128) & (squared > radius**2)).astype(np.uint8)
    contours, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    allowed = squared > (radius + 1.5)**2
    allowed[:2] = allowed[-2:] = False
    allowed[:, :2] = allowed[:, -2:] = False
    runs = []
    for contour in contours:
        xy = contour[:, 0, :]
        if len(xy) < 6:
            continue
        keep = allowed[xy[:, 1], xy[:, 0]]
        if keep.all() or not keep.any():
            continue
        # Roll to a discarded point so the circular order has a defined break.
        cut = np.flatnonzero(~keep)[0]
        keep = np.roll(keep, -cut)
        xy = np.roll(xy, -cut, axis=0)
        breaks = np.flatnonzero(np.diff(np.r_[False, keep, False]))
        for first, last in breaks.reshape(-1, 2):
            chain = xy[first:last]
            if len(chain) >= 6:
                runs.append(chain)
    return runs


def visible_ports(image, center, radius):
    """Orient each visible run from any tip bordering the trial disk."""
    ports = []
    for run in visible_runs(image, center, radius):
        for ordered in (run, run[::-1]):
            if np.sum((ordered[0] - center)**2) <= (radius + 3)**2:
                ports.append(ordered)
    return sorted(ports, key=lambda p: tuple(p[:6].ravel()))


def bridge(anchor, target):
    """A cubic curve joining the tips, aligned to the first five visible pixels of each chain."""
    a, b = anchor[0], target[0]
    chord = b - a
    length = np.linalg.norm(chord)
    if length < MIN_JOIN_LENGTH:
        return None
    v = direction(a - walk(anchor, [5])[0])
    w = direction(walk(target, [5])[0] - b)
    angles = np.rad2deg(np.arccos(np.clip([v @ direction(chord), w @ direction(chord)], -1, 1)))
    if max(angles) > MAX_JOIN_ANGLE:
        return None
    t = np.linspace(0, 1, 25)[:, None]
    path = a + (3*t**2 - 2*t**3)*chord + length*t*(1-t)*((1-t)*v - t*w)
    return path, np.r_[length, angles]


def quadratic_join(anchor, destination, *, max_departure_angle=MAX_JOIN_ANGLE):
    """Join two tips with the departure tangent constrained by the starting trace."""
    start = anchor[0]
    chord = destination - start
    length = np.linalg.norm(chord)
    if length < MIN_JOIN_LENGTH:
        return None
    heading = direction(start - walk(anchor, [5])[0])
    alignment = heading @ chord
    # An exactly reversed tangent makes the curve double back through zero speed.
    if not heading.any() or alignment <= -length * (1 - 1e-12):
        return None
    if max_departure_angle is not None and alignment < length * np.cos(np.deg2rad(max_departure_angle)):
        return None
    velocity = length * heading
    t = np.linspace(0, 1, 25)[:, None]
    return start + t * velocity + t**2 * (chord - velocity)


def similar_options(first, second):
    # Both choices must have similar distance, takeoff angle and arrival angle.
    return np.all(np.abs(first - second) <= [5, 25, 25])


def public_pairs(ports, center, radius):
    for anchor in ports:
        options = []
        for target in ports:
            result = bridge(anchor, target)
            if result is None:
                continue
            path, features = result
            if np.min(np.linalg.norm(path - center, axis=1)) > radius - 2:
                continue
            options.append((target, features))
        for (a, fa), (b, fb) in combinations(options, 2):
            if np.linalg.norm(a[0] - b[0]) < 4 or not similar_options(fa, fb):
                continue
            yield (anchor, a, b)


def extrapolate(chain, distances):
    """Continue the visible tip with the turn rate estimated from its first ten pixels."""
    tip, middle, far = walk(chain, [0, 5, 10])
    first, second = direction(middle-far), direction(tip-middle)
    turn = np.arctan2(first[0]*second[1] - first[1]*second[0], first @ second)
    rate = turn / 5
    heading = np.arctan2(second[1], second[0]) + turn / 2
    angles = heading + rate*(distances[:-1] + distances[1:])/2
    steps = np.column_stack((np.cos(angles), np.sin(angles))) * np.diff(distances)[:, None]
    return tip + np.vstack(([0., 0.], np.cumsum(steps, axis=0)))


def option_scores(anchor, target, radius, model):
    path, features = bridge(anchor, target)
    length, departure, arrival = features
    local = length / (2*radius) + (departure + arrival) / 90
    halves = (path[:13], path[12:][::-1])
    errors = []
    for chain, half in zip((anchor, target), halves):
        along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(half, axis=0), axis=1))]
        errors.append(model.error(extrapolate(chain, along), half))
    # If the same visible run reaches both tips, completing this gap closes a loop.
    returns = (np.linalg.norm(anchor[-1]-target[0]) <= 1.5
               and np.linalg.norm(target[-1]-anchor[0]) <= 1.5)
    return dict(local=local, curve_vsa=float(np.mean(errors)), closes_visible_loop=int(returns),
                length=length, departure=departure, arrival=arrival)


METHODS = ("local", "curve_vsa", "context")


def predict(trial, model):
    """Public replay interface. Only the three visible chains and gap radius enter scoring."""
    anchor, a, b = (np.asarray(trial[k]) for k in ("anchor", "A", "B"))
    return compare_options([option_scores(anchor, chain, trial["radius"], model) for chain in (a, b)])


def compare_options(options):
    result = {}
    for label, scores in zip("AB", options):
        result.update({f"{key}_{label}": value for key, value in scores.items()})
    for method in METHODS:
        if method == "context" and options[0]["closes_visible_loop"] != options[1]["closes_visible_loop"]:
            result[method] = "A" if options[0]["closes_visible_loop"] else "B"
            continue
        key = "local" if method == "context" else method
        delta = options[0][key] - options[1][key]
        result[method] = "tie" if abs(delta) <= 1e-8 else ("A" if delta < 0 else "B")
    return result


def public_trial(chains, center, radius, file):
    return dict(file=file, center=list(center), radius=radius,
                **dict(zip(("anchor", "A", "B"), chains)))


def answer(trial, outline, distance, flat):
    anchor, a, b = (np.asarray(trial[k]) for k in ("anchor", "A", "B"))
    def distances(chain):
        points = np.rint(walk(chain, np.arange(7))).astype(int)
        return distance[points[:, 1], points[:, 0]]

    def on(ds):
        return ds[0] <= 2 and (ds <= 2).sum() >= 6

    if not on(distances(anchor)):
        return None
    for label, candidate, distractor in (("A", a, b), ("B", b, a)):
        other = distances(distractor)
        if not on(distances(candidate)) or other[0] < 3 or (other <= 2).sum() > 1:
            continue
        arc = reference_arc(anchor[0], candidate[0], outline)
        radial = np.linalg.norm(arc - trial["center"], axis=1)
        if max(radial) > trial["radius"] + 5 or min(radial) > trial["radius"] - 2:
            continue
        return dict(correct=label, arc=arc.tolist(), originally_flat=int(flat[arc[:, 1], arc[:, 0]].sum()))
    return None


def screen(development, model, rng):
    proposals = []
    for file in sorted(development.glob("*.png")):
        image = np.asarray(Image.open(file))
        for radius in (9, 14):
            for y in range(radius+4, image.shape[0]-radius-3, 7):
                for x in range(radius+4, image.shape[1]-radius-3, 7):
                    center = (x, y)
                    ports = visible_ports(image, center, radius)
                    cache = {}
                    for chains in public_pairs(ports, center, radius):
                        anchor, a, b = chains
                        if rng.integers(2):
                            a, b = b, a
                        trial = public_trial((anchor, a, b), center, radius, file.name)
                        # Multiple trials at one aperture often reuse a proposed join.
                        local_options = []
                        for target in (a, b):
                            key = id(anchor), id(target)
                            if key not in cache:
                                cache[key] = option_scores(anchor, target, radius, model)
                            local_options.append(cache[key])
                        proposals.append((trial, compare_options(local_options)))
    return proposals


def matched_controls(model, rng):
    """Change which branch returns outside the disk while keeping the local pixels identical."""
    records = []
    center = np.array([64, 64])
    for radius in (12, 18):
        for offset in (4, 7):
            for rotation in range(4):
                def rotate(xy):
                    result = np.asarray(xy) - center
                    for _ in range(rotation):
                        result = np.column_stack((-result[:, 1], result[:, 0]))
                    return (result + center).astype(np.int32)

                swap = rng.integers(2)
                paired = []
                for sign in (-1, 1):
                    image = np.full((129, 129), 192, np.uint8)
                    # All three stubs extend through the hole in the drawing.
                    route = [(60,64), (32,64), (21,64+sign*15), (21,64+sign*32),
                             (38,64+sign*43), (99,64+sign*43), (113,64+sign*27),
                             (113,64+sign*17), (100,64+sign*offset), (66,64+sign*offset)]
                    distractor = [(66,64-sign*offset), (100,64-sign*offset),
                                  (113,64-sign*17), (128,64-sign*17)]
                    cv2.polylines(image, [rotate(route)], True, 64, 1)
                    cv2.polylines(image, [rotate(distractor)], False, 64, 1)
                    ports = visible_ports(image, center, radius)
                    tips = rotate([(64-radius-2,64), (64+radius+1,64-offset),
                                   (64+radius+1,64+offset)])
                    anchor, upper, lower = [min(ports, key=lambda p: np.linalg.norm(p[0]-tip)) for tip in tips]
                    a, b = (lower, upper) if swap else (upper, lower)
                    trial = public_trial((anchor, a, b), center.tolist(), radius, "control")
                    prediction = predict(trial, model)
                    geom = [np.array([prediction[f"{k}_{letter}"] for k in ("length","departure","arrival")])
                            for letter in "AB"]
                    if not similar_options(*geom):
                        raise ValueError("Control candidates fail the local matching rule")
                    truth = dict(correct="A" if (sign == -1) != bool(swap) else "B",
                                 pair=f"r{radius}_d{offset}_rotation{rotation}")
                    paired.append((trial, prediction, truth, image))
                # The visible pixels are identical within 29 pixels of the center.
                y, x = np.ogrid[:129,:129]
                squared = (x-64)**2+(y-64)**2
                near = (squared > radius**2) & (squared <= 29**2)
                assert np.array_equal(paired[0][3][near], paired[1][3][near])
                for key in ("anchor","A","B"):
                    assert np.array_equal(paired[0][0][key][:8], paired[1][0][key][:8])
                records.extend(paired)
    return records


def select_portraits(benchmark, proposals, rng, *, retain_nonoverlapping=True):
    # Only this stage opens the key and reference masks. All proposals already have predictions.
    by_file = defaultdict(list)
    for trial, prediction in proposals:
        by_file[trial["file"]].append((trial, prediction))
    views = [r for r in read_rows(benchmark / "answers/manifest.csv") if r["split"] == "development"]
    eligible_files = {Path(row["file"]).name for row in views}
    if set(by_file) - eligible_files:
        raise ValueError("Unexpected source outside the development set")
    records, audit = [], []
    for row in views:
        filename = Path(row["file"]).name
        image = np.asarray(Image.open(benchmark / row["file"]))
        mask = np.asarray(Image.open(benchmark / "answers" / (row["animal"]+"_silhouette.png")), dtype=np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = max(contours, key=cv2.contourArea)[:,0,:]
        off = np.ones(mask.shape, dtype=bool)
        off[outline[:,1], outline[:,0]] = False
        distance = ndimage.distance_transform_edt(off)
        flat = ndimage.minimum_filter(image, 3) == ndimage.maximum_filter(image, 3)
        pool = by_file[filename]
        qualified = 0
        chosen = []
        for index in rng.permutation(len(pool)):
            trial, prediction = pool[index]
            truth = answer(trial, outline, distance, flat)
            if truth is None:
                continue
            qualified += 1
            # One trial per nonoverlapping disk in a view, chosen without scorer results.
            if retain_nonoverlapping and any(
                np.linalg.norm(np.subtract(trial["center"], center)) < trial["radius"] + r
                for center, r in chosen
            ):
                continue
            if retain_nonoverlapping:
                chosen.append((trial["center"], trial["radius"]))
            truth.update(animal=row["animal"], view=row["view"], source=filename)
            records.append((trial, prediction, truth, image))
        audit.append(dict(source=filename, animal=row["animal"], view=row["view"], proposed=len(pool),
                          qualified=qualified, retained=len(chosen)))
    return records, audit


def write_jsonl(file, rows):
    with file.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def read_jsonl(file):
    with file.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def baseline_submission(trials, predictions):
    rows = []
    for trial, prediction in zip(trials, predictions, strict=True):
        choice = prediction["context"]
        row = dict(id=trial["id"], choice=choice)
        if choice != "tie":
            path, _ = bridge(np.asarray(trial["anchor"]), np.asarray(trial[choice]))
            row["path"] = path.tolist()
        rows.append(row)
    return rows


def evaluate(submission, answers):
    """Grade saved choices and, when supplied, ordered paths in image coordinates."""
    by_id = {r["id"]: r for r in submission}
    if len(by_id) != len(submission) or len(by_id) != len(answers) or set(by_id) != {a["id"] for a in answers}:
        raise ValueError("Provide one submission row per answer ID")
    rows = []
    for truth in answers:
        proposal = by_id[truth["id"]]
        choice = proposal["choice"]
        if choice not in ("A", "B", "tie"):
            raise ValueError("choice must be A, B or tie")
        row = dict(id=truth["id"], choice=choice, correct=truth["correct"],
                   credit=.5 if choice == "tie" else float(choice == truth["correct"]),
                   arc_error="", arc_passes="")
        if "path" in proposal:
            path = np.asarray(proposal["path"], dtype=float)
            if choice == "tie" or path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
                raise ValueError("A drawn path needs a destination and at least two finite (x, y) points")
            if "arc" in truth:
                row["arc_error"], row["arc_passes"] = grade_path(path, truth["arc"])
        rows.append(row)
    return rows


def summary(rows):
    result = []
    groups = {"controls": [r for r in rows if "pair" in r], "portraits": [r for r in rows if "animal" in r]}
    groups["portraits with original contrast loss"] = [r for r in groups["portraits"] if r["originally_flat"]]
    for animal in sorted({r["animal"] for r in groups["portraits"]}):
        groups[animal] = [r for r in groups["portraits"] if r["animal"] == animal]
    for name, group in groups.items():
        for method in METHODS:
            correct = sum(r[method] == r["correct"] for r in group)
            ties = sum(r[method] == "tie" for r in group)
            loops = sum(r["closes_visible_loop_A"] != r["closes_visible_loop_B"] for r in group)
            result.append(dict(group=name, method=method, trials=len(group), correct=correct, ties=ties,
                               wrong=len(group)-correct-ties, correct_is_A=sum(r["correct"] == "A" for r in group),
                               unique_visible_return=loops,
                               correct_target_cubic_passes=sum(r["arc_passes_"+r["correct"]] for r in group)
                               if group and "animal" in group[0] else "",
                               accuracy_half_credit_for_ties=(correct+.5*ties)/len(group) if group else ""))
    return result


def plot_examples(trials, answers, images, output):
    examples = []
    for trial, truth in zip(trials, answers, strict=True):
        if "pair" in truth and len(examples) < 2:
            title = "Same local choices, changed outer route"
        elif "animal" in truth and truth["view"] != "plain" and truth["originally_flat"]:
            title = truth["animal"].split("_",1)[1]+" / "+truth["view"].replace("_"," ")
        else:
            continue
        examples.append((trial, truth, images[trial["id"]], title))
        if "animal" in truth:
            break
    fig, axes = plt.subplots(len(examples), 2, squeeze=False, figsize=(8.1, 3.25*len(examples)))
    for (trial, truth, image, title), (ax, zoom) in zip(examples, axes):
        cx, cy = trial["center"]
        for panel in (ax, zoom):
            panel.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            panel.add_patch(plt.Circle((cx,cy), trial["radius"], color="#adb2ba"))
            panel.set(xticks=[], yticks=[])
            for label, color in zip(("anchor","A","B"), ("#12756d","#b55d00","#5654b3")):
                chain = np.asarray(trial[label])
                # Color only the local stubs. Coloring an entire returning run
                # would disclose chain membership even in the zoomed local view.
                stub = walk(chain, np.arange(9))
                panel.plot(*stub.T, color=color, lw=2)
                panel.scatter(*chain[0], s=18, color=color)
            for label, color in (("A","#b55d00"),("B","#5654b3")):
                path, _ = bridge(np.asarray(trial["anchor"]), np.asarray(trial[label]))
                panel.plot(*path.T, ls="--", lw=1.3, color=color)
        span = trial["radius"] + 12
        zoom.set(xlim=(cx-span,cx+span), ylim=(cy+span,cy-span))
        if "arc" in truth:
            zoom.plot(*np.array(truth["arc"]).T, color="#dc2660", lw=1.3)
        ax.set_title(title)
        zoom.set_title(f'Answer: {truth["correct"]}' + (" (reference in pink)" if "arc" in truth else ""))
    fig.suptitle("Teal: starting chain    Orange: A    Purple: B    Dashed: possible connections", fontsize=10)
    fig.tight_layout(rect=(0,0,1,.97))
    fig.savefig(output, dpi=140)
    plt.close(fig)


def run(benchmark, output):
    model = LocalCurveVSA(seed=0)
    controls = matched_controls(model, np.random.default_rng(31))
    proposals = screen(benchmark / "stimuli/development", model, np.random.default_rng(32))
    portraits, audit = select_portraits(benchmark, proposals, np.random.default_rng(33))
    images, trials, answers, predictions = {}, [], [], []
    for i, (trial, prediction, truth, image) in enumerate(controls + portraits):
        key = f"trial_{i+1:04d}"
        trial = dict(trial)
        trial.pop("file")
        trials.append(dict(id=key, **{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in trial.items()}))
        image = image.copy()
        cv2.circle(image, tuple(trial["center"]), trial["radius"], 128, -1)
        images[key] = image
        answers.append(dict(id=key, **truth))
        predictions.append(dict(id=key, **prediction))
    save_results(trials, answers, predictions, images, audit, output)


def save_results(trials, answers, predictions, images, audit, output):
    output.mkdir(parents=True, exist_ok=True)
    scored = []
    for trial, truth, prediction in zip(trials, answers, predictions, strict=True):
        if "arc" in truth:
            for label in ("A", "B"):
                path, _ = bridge(np.asarray(trial["anchor"]), np.asarray(trial[label]))
                error, passes = grade_path(path, truth["arc"])
                truth[f"arc_error_{label}"] = error
                truth[f"arc_passes_{label}"] = passes
        scored.append({**truth, **prediction})
    write_jsonl(output/"trials.jsonl", trials)
    np.savez_compressed(output/"images.npz", **images)
    write_jsonl(output/"answers.jsonl", answers)
    write_csv(output/"predictions.csv", predictions)
    submission = baseline_submission(trials, predictions)
    write_jsonl(output/"baseline_submission.jsonl", submission)
    write_csv(output/"baseline_evaluation.csv", evaluate(submission, answers))
    write_csv(output/"summary.csv", summary(scored))
    write_csv(output/"screening.csv", audit)
    plot_examples(trials, answers, images, output/"examples.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/edge_chain_choices")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", type=Path, help="Read only this public trials.jsonl and write predictions to --output")
    modes.add_argument("--evaluate", type=Path, help="Grade saved JSONL rows containing id, choice and optional path")
    parser.add_argument("--answers", type=Path, default=ROOT / "outputs/edge_chain_choices/answers.jsonl")
    args = parser.parse_args()
    if args.replay:
        model = LocalCurveVSA(seed=0)
        args.output.mkdir(parents=True, exist_ok=True)
        trials = read_jsonl(args.replay)
        predictions = [dict(id=t["id"], **predict(t, model)) for t in trials]
        write_csv(args.output / "predictions.csv", predictions)
        write_jsonl(args.output / "baseline_submission.jsonl", baseline_submission(trials, predictions))
    elif args.evaluate:
        result = evaluate(read_jsonl(args.evaluate), read_jsonl(args.answers))
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output / "evaluation.csv", result)
    else:
        run(args.benchmark, args.output)
