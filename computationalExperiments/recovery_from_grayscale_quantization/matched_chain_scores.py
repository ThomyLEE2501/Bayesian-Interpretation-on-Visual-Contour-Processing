"""Step 4. Compare direct and vector scoring on identical public edge-chain proposals."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from contour_models.local_curve_vsa import LocalCurveVSA, direct_curve_error, local_curve_features
from .edge_chain_choices import bridge, direction, extrapolate, read_jsonl, visible_runs, walk
from .make_outline_benchmark import ROOT, write_csv
from .score_local_curves import read_rows


SEEDS = range(8)
SCORERS = ["direct"] + [f"vsa_{s}" for s in SEEDS]
ORDERS = ("ordered", "shuffle_1", "shuffle_2", "shuffle_3", "shuffle_4")


class MatchedScores:
    def __init__(self, dim=512):
        if dim < 2 or dim % 2:
            raise ValueError("Position codes need an even number of real components")
        self.curves = [LocalCurveVSA(dim=dim, seed=s) for s in SEEDS]
        # One position uses two coordinate rows. Two bound positions use four.
        # Each cosine/sine pair uses two real components.
        self.frequencies = np.stack([np.random.default_rng([s, 431]).normal(size=(4, dim // 2))
                                     for s in SEEDS])

    def positions(self, difference):
        delta = np.asarray(difference).ravel()
        direct = np.exp(-.5 * (delta @ delta))
        # Dot product of phase codes for two positions, calculated from the
        # phase difference. Binding endpoints adds their phases per component.
        phase = delta @ self.frequencies[:, :len(delta)]
        return np.r_[direct, np.cos(phase).mean(axis=1)]

    def curves_by_order(self, visible, proposed, permutations):
        codes = [model.encode_features(proposed) for model in self.curves]
        result = []
        for order in permutations:
            measured = visible[order]
            direct = np.exp(-.5 * np.square(measured-proposed).sum(axis=1)).mean()
            vectors = [model.encode_features(measured) @ code for model, code in zip(self.curves, codes)]
            result.append([direct, *vectors])
        return np.asarray(result)


def bend_orders(chain):
    # Local fingerprint keeps the shuffle fixed across A/B and across paired
    # worlds when the same observed stub occurs. No answer or option label enters.
    stub = walk(chain, np.arange(11))
    digest = hashlib.blake2s(np.round(stub, 5).astype("<f8").tobytes(), digest_size=8).digest()
    seed = int.from_bytes(digest, "little")
    orders = [np.arange(7)]
    for repeat in range(1, len(ORDERS)):
        inside = np.random.default_rng([seed, repeat]).permutation(np.arange(1, 6))
        if np.array_equal(inside, np.arange(1, 6)):
            inside = np.roll(inside, 1)
        orders.append(np.r_[0, inside, 6])
    return orders


def local_match_length(chain, half_path):
    """Distance walked on both curves for the local comparison, in pixels."""
    return min(10., *(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in (chain, half_path)))


def local_match_windows(chain, half_path, *, max_length=10.):
    """Trace the reflected guide and the proposed bend outwards from the same endpoint."""
    length = min(max_length, local_match_length(chain, half_path))
    distances = np.linspace(0, length, 33)
    observed = walk(chain, distances) - chain[0]
    tangent = direction(walk(chain, [5])[0] - chain[0])
    # Reflect the visible stub across the line perpendicular to its tip direction.
    # A circular arc continued at the same curvature has exactly this symmetry.
    continued = observed - 2 * (observed @ tangent)[:, None] * tangent
    proposed = walk(half_path, distances)
    return continued, proposed


def local_match(chain, half_path, scores, ordered_only=False):
    continued, proposed = local_match_windows(chain, half_path)
    return scores.curves_by_order(local_curve_features(continued), local_curve_features(proposed),
                                  [np.arange(7)] if ordered_only else bend_orders(chain))


def exterior_join(a, b, center, radius):
    delta = b - a
    squared = delta @ delta
    if squared > 6**2:
        return False
    t = np.clip(((center-a) @ delta) / squared, 0, 1) if squared else 0
    nearest = a + t*delta - center
    return nearest @ nearest >= radius**2


def route_evidence(anchor, target, runs, center, radius, size, scores):
    """Check an outside return, directly or via one other open, visible run."""
    comparisons = []

    def add(left, right):
        if all(exterior_join(a, b, center, radius) for a, b in zip(left, right)):
            comparisons.append((np.asarray(left)-right).ravel() / 2.)

    add([anchor[-1], target[-1]], np.array([target[0], anchor[0]]))
    reciprocal = len(comparisons)
    far = np.array([anchor[-1], target[-1]])
    # A run stopped by the image frame has no observed continuation beyond it.
    if np.all((far > 3) & (far < np.array(size[::-1])-4)):
        for run in runs:
            if any(np.array_equal(run, p) or np.array_equal(run[::-1], p) for p in (anchor, target)):
                continue
            ends = run[[0,-1]]
            add(far, ends)
            add(far, ends[::-1])
    evidence = np.zeros(len(SCORERS))
    for delta in comparisons:
        evidence = np.maximum(evidence, scores.positions(delta))
    return evidence, reciprocal, len(comparisons)-reciprocal


def option(anchor, target, runs, center, radius, size, scores):
    path, _ = bridge(anchor, target)
    span = scores.positions((anchor[0]-target[0]) / (2*radius))
    bend = (local_match(anchor, path[:13], scores) + local_match(target, path[12:][::-1], scores)) / 2
    route, reciprocal, relay = route_evidence(anchor, target, runs, center, radius, size, scores)
    return dict(span=span, bend=bend, route=route, reciprocal=reciprocal, relay=relay)


def choose(a, b):
    if abs(a-b) <= 1e-8:
        return "tie"
    return "A" if a > b else "B"


def earlier_curve_scores(trial, model):
    """Matched replay of the earlier curve-only rule, using its original extrapolated paths."""
    anchor = np.asarray(trial["anchor"])
    result = dict(id=trial["id"])
    for label in "AB":
        target = np.asarray(trial[label])
        path, _ = bridge(anchor, target)
        comparisons = []
        for chain, half in zip((anchor,target), (path[:13],path[12:][::-1])):
            along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(half, axis=0), axis=1))]
            visible = local_curve_features(extrapolate(chain, along))
            candidate = local_curve_features(half)
            comparisons.append([direct_curve_error(visible, candidate),
                                model.errors_from_features(visible, [candidate])[0]])
        result[f"direct_{label}"], result[f"vsa_{label}"] = np.mean(comparisons, axis=0)
    for method in ("direct","vsa"):
        result[method] = choose(-result[method+"_A"], -result[method+"_B"])
    return result


def predict_trial(trial, image, scores):
    runs = visible_runs(image, trial["center"], trial["radius"])
    return predict_from_runs(trial, image.shape, runs, scores)


def predict_from_runs(trial, size, runs, scores):
    """Keep the scoring rule fixed when comparing image-to-chain extraction methods."""
    anchor, a, b = (np.asarray(trial[k]) for k in ("anchor", "A", "B"))
    center, radius = np.asarray(trial["center"]), trial["radius"]
    options = [option(anchor, target, runs, center, radius, size, scores) for target in (a, b)]
    # The earlier rule only defines a reporting subset. It is not a score input.
    returns = [max(np.linalg.norm(anchor[-1]-t[0]), np.linalg.norm(t[-1]-anchor[0])) <= 1.5 for t in (a,b)]
    rows = []
    for i, order in enumerate(ORDERS):
        for j, scorer in enumerate(SCORERS):
            row = dict(id=trial["id"], order=order, scorer=scorer, unique_return=int(returns[0] != returns[1]))
            for label, opt in zip("AB", options):
                span, shape, route = opt["span"][j], opt["bend"][i,j], opt["route"][j]
                row.update({f"span_{label}": span, f"bend_{label}": shape, f"route_{label}": route,
                            f"local_{label}": (span+shape)/2, f"score_{label}": (span+shape+route)/3,
                            f"direct_routes_{label}": opt["reciprocal"], f"relay_routes_{label}": opt["relay"]})
            row["choice"] = choose(row["score_A"], row["score_B"])
            row["local_choice"] = choose(row["local_A"], row["local_B"])
            rows.append(row)
    return rows


def predict_public(source, output):
    trials = read_jsonl(source / "trials.jsonl")
    model = MatchedScores()
    with np.load(source / "images.npz") as images:
        ids = {trial["id"] for trial in trials}
        if ids != set(images.files) or len(ids) != len(trials):
            raise ValueError("Public trial IDs must be unique and match the masked images")
        rows = [r for trial in trials for r in predict_trial(trial, images[trial["id"]], model)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "predictions.csv", rows)
    write_csv(output / "earlier_curve_scores.csv", [earlier_curve_scores(t, model.curves[0]) for t in trials])


def summarize(output, key_file):
    predictions = read_rows(output / "predictions.csv")
    keys = read_jsonl(key_file)
    truths = {r["id"]: r for r in keys}
    if len(truths) != len(keys) or set(truths) != {r["id"] for r in predictions}:
        raise ValueError("Predictions and answer key disagree on trial IDs")
    decisions = {(r["id"], r["order"], r["scorer"]): r["choice"] for r in predictions}
    if len(decisions) != len(truths)*len(ORDERS)*len(SCORERS) or len(decisions) != len(predictions):
        raise ValueError("Incomplete or duplicated matched comparisons")
    grouped = defaultdict(list)
    for r in predictions:
        truth = truths[r["id"]]
        direct = decisions[r["id"], r["order"], "direct"]
        ordinary = decisions[r["id"], "ordered", r["scorer"]]
        r.update(correct=truth["correct"], direct=direct, ordered=ordinary,
                 animal=truth.get("animal",""), pair=truth.get("pair",""))
        if "pair" in truth:
            groups = ["controls"]
        else:
            groups = ["portraits", truth["animal"], "unique return" if r["unique_return"]=="1" else "no unique return"]
        for group in groups:
            grouped[group, r["order"], r["scorer"]].append(r)
    results = []
    for (group, order, scorer), rows in grouped.items():
        right = sum(r["choice"] == r["correct"] for r in rows)
        ties = sum(r["choice"] == "tie" for r in rows)
        pairs = defaultdict(list)
        for r in rows:
            if r["pair"]:
                pairs[r["pair"]].append(r["choice"] == r["correct"])
        results.append(dict(group=group, order=order, scorer=scorer, trials=len(rows), correct=right,
                            ties=ties, credit=right+.5*ties,
                            direct_agreement=sum(r["choice"]==r["direct"] for r in rows),
                            changed_from_ordered=sum(r["choice"]!=r["ordered"] for r in rows),
                            context_changed=sum(r["choice"]!=r["local_choice"] for r in rows),
                            context_helped=sum(r["choice"]==r["correct"]!=r["local_choice"] for r in rows),
                            context_hurt=sum(r["local_choice"]==r["correct"]!=r["choice"] for r in rows),
                            both_in_pair=sum(len(v)==2 and all(v) for v in pairs.values()) if pairs else ""))
    write_csv(output / "decisions.csv", [{k:r[k] for k in ("id","animal","pair","unique_return","order","scorer",
                                                           "choice","local_choice","direct","ordered","correct")}
                                         for r in predictions])
    write_csv(output / "summary.csv", results)


def plot_context_choices(source, output):
    """Show a correction and a new error after adding outside-route evidence."""
    decisions = read_rows(output / "decisions.csv")
    changed = [r for r in decisions if r["animal"] and r["scorer"] == "direct" and r["order"] == "ordered"
               and r["local_choice"] != r["choice"]]
    errors = [r for r in changed if r["local_choice"] == r["correct"]]
    helped = [r for r in changed if r["choice"] == r["correct"]]
    if not errors or not helped:
        return
    error = errors[0]
    correction = next((r for r in helped if r["animal"] != error["animal"]), helped[0])
    trials = {r["id"]: r for r in read_jsonl(source / "trials.jsonl")}
    truths = {r["id"]: r for r in read_jsonl(source / "answers.jsonl")}
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.4), layout="constrained")
    colors = {"anchor":"#1c897a", "A":"#d56a00", "B":"#7657c0"}
    with np.load(source / "images.npz") as images:
        for panels, row in zip(axes, (correction, error)):
            key = row["id"]
            trial, truth = trials[key], truths[key]
            anchor = np.asarray(trial["anchor"])
            for ax in panels:
                ax.imshow(images[key], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                for label, color in colors.items():
                    chain = np.asarray(trial[label])
                    stub = walk(chain, np.arange(9))
                    ax.plot(*stub.T, color=color, lw=2.2)
                    if label != "anchor":
                        path, _ = bridge(anchor, chain)
                        ax.plot(*path.T, ls="--", lw=1.6, color=color)
            local, choice, correct = (row[k] for k in ("local_choice", "choice", "correct"))
            panels[0].set_title(f"{truth['animal'].split('_', 1)[1].title()} / {truth['view'].replace('_', ' ')}")
            panels[0].set_xlabel(f"Local choice {local}    With route {choice}")
            cx, cy = trial["center"]
            span = trial["radius"] + 11
            panels[1].set(xlim=(cx-span,cx+span), ylim=(cy+span,cy-span), title=f"Reference follows {correct}")
            panels[1].plot(*np.array(truth["arc"]).T, color="#db2362", lw=1.3)
            panels[1].set_xlabel(key)
    fig.suptitle("Teal starting chain     Orange A     Purple B     Pink reference", fontsize=10)
    fig.savefig(output / "examples.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/edge_chain_choices")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/matched_chain_scores")
    parser.add_argument("--predict-only", action="store_true", help="Run using only trials.jsonl and images.npz")
    args = parser.parse_args()
    predict_public(args.source, args.output)
    if not args.predict_only:
        summarize(args.output, args.source / "answers.jsonl")
        plot_context_choices(args.source, args.output)
