"""Step 6a. Fit on five portraits, keep both joins and predict the sixth before grading."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from contour_models.contour_competition import strongest
from contour_models.contour_prior import ContourPrior, SHAPES, axis, hint_scores
from .edge_chain_choices import grade_path, read_jsonl, write_jsonl
from .make_outline_benchmark import DEVELOPMENT, ROOT
from .matched_chain_scores import MatchedScores, SEEDS
from .pre_step5_binding import NAMES, load_public_scores
from .pre_step5_shapes import candidate_paths
from .step5_resonator import save_json


def public_features(inputs, trials):
    """Separate the original local score into proximity and continuation without labels."""
    if NAMES != [c + "/" + b for c in "AB" for b in SHAPES]:
        raise ValueError("Curve dictionary changed")
    ids = [t["id"] for t in trials]
    positions = MatchedScores()
    spans = []
    for t in trials:
        anchor = np.asarray(t["anchor"][0])
        spans.append([positions.positions((anchor - t[c][0]) / (2 * t["radius"]))[1:] for c in "AB"])
    proximity = np.array(spans).swapaxes(1, 2)
    with np.load(inputs / "pre_step6" / "cues.npz") as data:
        index = {i: n for n, (src, i) in enumerate(data["ids"]) if src == "original"}
        if data["names"].tolist() != NAMES or set(ids) != set(index) or len(ids) != len(index):
            raise ValueError("Frozen observations disagree with the marked trials")
        take = [index[i] for i in ids]
        local, route, longer, remote = [
            3 * data[k][take].reshape(len(take), len(SEEDS), 2, len(SHAPES))
            for k in ("local", "route", "longer", "remote")]
    if np.ptp(route, axis=-1).max() > 1e-10 or np.ptp(remote, axis=-1).max() > 1e-10:
        raise ValueError("Outside route evidence must be shared by bends to one tip")
    bends = local - proximity[..., None]
    tips = np.stack((proximity, bends.mean(-1), bends.max(-1), route[..., 0],
                     longer.mean(-1), remote[..., 0]), axis=-1)
    shapes = np.stack((bends, longer), axis=-1)
    frozen = (local + route) / 3
    saved_ids, scores = load_public_scores(inputs / "pre_step5")
    check = np.stack([scores[s] for s in SEEDS], axis=1)[[saved_ids.index(i) for i in ids]]
    if not np.allclose(frozen.reshape(check.shape), check, rtol=0, atol=1e-10):
        raise ValueError("Failed to recover the twelve frozen scores")
    return tips, shapes, frozen


def fit_fold(trials, tip, bend, training, excluded, cohort=DEVELOPMENT):
    """Only training records may supply labels or reference coordinates to this fit."""
    if excluded not in cohort or {k["animal"] for k in training.values()} != set(cohort) - {excluded}:
        raise ValueError("Expected every training animal except the one under test")
    rows, correct, distances = [], [], []
    for j, t in enumerate(trials):
        if t["id"] not in training:
            continue
        key = training[t["id"]]
        target = key["correct"]
        paths = dict(candidate_paths(np.asarray(t["anchor"]), np.asarray(t[target])))
        rows.append(j)
        correct.append("AB".index(target))
        distances.append([grade_path(paths[b], key["arc"])[0] for b in SHAPES])
    if len(rows) != len(training):
        raise ValueError("Missing training trial")
    return ContourPrior.fit(tip[rows], bend[rows], np.array(correct), np.array(distances))


def decisions(t, seed, scores, branches, frozen):
    """All outputs, including both directions of the hypothetical cue, precede grading."""
    axes = [axis(t["anchor"][0], t[c][0]) for c in "AB"]
    choices = {}
    masks = {key: strongest(value) for key, value in branches.items()}
    masks["fixed_bend"] = strongest(frozen)
    for name, index in (("straight", 1), ("cubic", 0)):
        masks[name] = np.broadcast_to(np.arange(6) == index, (2, 6))

    def choose(s, mask):
        return [NAMES[j] for j in np.flatnonzero(strongest(s)[:, None] & mask)]

    for name, mask in masks.items():
        choices[name] = choose(scores, mask)
    support = {"none": float(softmax(scores)[1])}
    for name, sign in (("horizontal", 1), ("vertical", -1)):
        updated = hint_scores(scores, axes, sign)
        support[name] = float(softmax(updated)[1])
        choices[name] = choose(updated, masks["combined"])
    retained = [NAMES[j] for j in np.flatnonzero(masks["combined"])]
    return dict(id=t["id"], seed=seed, axes=axes, support_B=support, retained=retained,
                choices=choices, bend_support=softmax(branches["combined"], axis=-1).tolist())


def predict(inputs, output):
    source = inputs / "edge_chain_choices"
    trials = read_jsonl(source / "trials.jsonl")
    tip, bend, frozen = public_features(inputs, trials)
    # Identify development groups only after assembling the blind cue arrays.
    records = [k for k in read_jsonl(source / "answers.jsonl") if "arc" in k]
    animals = {k["id"]: k["animal"] for k in records}
    if len(animals) != len(records) or len(records) != 136 or set(animals.values()) != set(DEVELOPMENT):
        raise ValueError("Expected only the six original development animals")
    predict_groups(trials, tip, bend, frozen, records, output)


def predict_groups(trials, tip, bend, frozen, records, output):
    """Fit only on the selected records and keep all views of each portrait together."""
    animals = {k["id"]: k["animal"] for k in records}
    cohort = set(animals.values())
    if (len(cohort) < 2 or not cohort <= set(DEVELOPMENT) or len(animals) != len(records)
            or not set(animals) <= {t["id"] for t in trials}):
        raise ValueError("Need distinct development portraits and unique trial identifiers")
    models, predictions = {}, []
    for held in sorted(cohort):
        train = {k["id"]: k for k in records if k["animal"] != held}
        test = [j for j, t in enumerate(trials) if animals.get(t["id"]) == held]
        model = fit_fold(trials, tip, bend, train, held, cohort)
        models[held] = dict(training_ids=sorted(train), test_ids=[trials[j]["id"] for j in test],
                            training_animals=sorted(cohort - {held}), **model.parameters())
        score, branches = model.score(tip[test], bend[test])
        for r, j in enumerate(test):
            for seed in SEEDS:
                row = decisions(trials[j], seed, score[r, seed],
                                {k: value[r, seed] for k, value in branches.items()}, frozen[j, seed])
                predictions.append(dict(excluded=held, **row))
    save_json(output / "models.json", models)
    write_jsonl(output / "predictions.jsonl", predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/step6_prior")
    parser.add_argument("--stage", choices=("predict", "grade", "all"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("predict", "all"):
        predict(args.inputs, args.output)
    if args.stage in ("grade", "all"):
        from .step6_evaluation import evaluate
        evaluate(args.inputs, args.output)
