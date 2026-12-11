"""Before learning a prior, separate selection, pairing and late visual evidence."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from contour_models.contour_competition import DELAY, SCALES, alternate, paired
from contour_models.contour_resonator import TIE_TOLERANCE
from .edge_chain_choices import direction, read_jsonl, visible_runs, walk, write_jsonl
from .make_outline_benchmark import ROOT, write_csv
from .matched_chain_scores import MatchedScores, SEEDS, local_match, route_evidence
from .pre_step5 import distant_heading
from .pre_step5_binding import NAMES, dictionary, pack_scores
from .pre_step5_shapes import candidate_paths, halves
from .second_break_controls import marked_trial, thin_stroke_runs
from .step5_resonator import observations, save_json


SOURCES = {"original": ("edge_chain_choices", ""), "position": ("second_break_controls", ""),
           "direction": ("pre_step5", "direction_")}
RULES = ("hard", "gradual", "linked")
EVIDENCE = ("local", "step5", "longer", "remote", "both", "both_upfront")


def long_match(chain, half, model):
    # Compare the last 15 pixels of visible contour with the direction to the
    # proposed midpoint. All three chains must support this longer measurement.
    incoming = direction(chain[0] - walk(chain, [15])[0])
    outgoing = direction(half[-1] - half[0])
    return model.positions((incoming - outgoing) / (2 * np.sin(np.deg2rad(25) / 2)))


def evidence(trial, image, strokes, model):
    """Return local, outside route, longer heading and detached heading, in Step 5 units."""
    center, radius = np.array(trial["center"]), trial["radius"]
    runs = (thin_stroke_runs if strokes else visible_runs)(image, center, radius)
    marked = marked_trial(trial, runs) if strokes else trial
    anchor, a, b = (np.asarray(marked[k]) for k in ("anchor", "A", "B"))
    enough = all(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() >= 15 for c in (anchor, a, b))
    rows = {}
    for label, target in zip("AB", (a, b)):
        span = model.positions((anchor[0] - target[0]) / (2 * radius))
        route = route_evidence(anchor, target, runs, center, radius, image.shape, model)[0]
        remote = distant_heading(anchor, target, runs, center, radius, model)
        for name, path in candidate_paths(anchor, target):
            left, right = halves(path)
            bend = (local_match(anchor, left, model, True)[0] +
                    local_match(target, right, model, True)[0]) / 2
            longer = ((long_match(anchor, left, model) + long_match(target, right, model)) / 2
                      if enough else np.zeros_like(span))
            # Index zero is the direct geometric comparison, outside this study.
            rows[label + "/" + name] = np.stack([span + bend, route, longer, remote])[:, 1:] / 3
    return np.stack([rows[name] for name in NAMES], axis=-1)


def public_cues(inputs):
    model = MatchedScores()
    ids, cues = [], []
    for source, (folder, prefix) in SOURCES.items():
        directory = inputs / folder
        trials = read_jsonl(directory / (prefix + "trials.jsonl"))
        with np.load(directory / (prefix + "images.npz")) as images:
            if sorted(images.files) != sorted(t["id"] for t in trials):
                raise ValueError("Each trial needs one public image")
            for t in trials:
                ids.append((source, t["id"]))
                cues.append(evidence(t, images[t["id"]], source != "original", model))
    return ids, np.stack(cues, axis=1)


def names(mask):
    return [NAMES[j] for j in np.flatnonzero(mask)]


def tips(mask):
    return "".join("AB"[j] for j in np.flatnonzero(mask))


def variants(local, route, longer, remote):
    base = local + route
    full = base + longer + remote
    return {"local": (local, local), "step5": (base, base),
            "longer": (base, base + longer), "remote": (base, base + remote),
            "both": (base, full), "both_upfront": (full, full)}


def predict(inputs, output):
    """Use only visible inputs and frozen observations. Save decisions before grading."""
    ids, cues = public_cues(inputs)
    np.savez_compressed(output / "cues.npz", ids=np.array(ids), names=NAMES,
                        local=cues[0], route=cues[1], longer=cues[2], remote=cues[3])
    rows = []
    for seed, frozen_ids, vectors, _, _, products, _ in observations(inputs / "pre_step5"):
        indices = [ids.index(("original", i)) for i in frozen_ids]
        # Reconstruct each observation from the four additive contributions.
        # Projection and overlap correction are linear, so they can be batched.
        flat = cues[:, :, seed, :].reshape(-1, len(NAMES))
        readout = pack_scores(flat, products)[2] @ products.T
        local, route, longer, remote = readout.reshape(4, len(ids), 2, 6)
        expected = vectors @ products.T
        actual = (local + route)[indices].reshape(expected.shape)
        if not np.allclose(expected, actual, rtol=0, atol=1e-10):
            raise ValueError("Original scores disagree with the frozen Step 5 observations")
        for variant, (start, end) in variants(local, route, longer, remote).items():
            for rule in RULES:
                if rule == "linked":
                    branches, picked = paired(end)
                    flat_end = end.reshape(len(ids), -1)
                    cutoff = np.partition(flat_end, -2, axis=1)[:, -2]
                    best_two = flat_end >= cutoff[:, None] - TIE_TOLERANCE
                    early = paired(start)[1].any(axis=2)
                    reverse = picked  # joint comparison is independent of order
                else:
                    early, picked = alternate(start, end, gradual=rule == "gradual")
                    _, reverse = alternate(start, end, gradual=rule == "gradual", reverse=True)
                for j, (source, trial) in enumerate(ids):
                    row = dict(source=source, id=trial, seed=seed, evidence=variant, rule=rule,
                               early=tips(early[j]), choice=names(picked[j]), reverse=names(reverse[j]))
                    if rule == "linked":
                        row["branches"] = names(branches[j])
                        row["best_two"] = names(best_two[j])
                    rows.append(row)
    write_jsonl(output / "predictions.jsonl", rows)


def mixtures():
    """Known mixtures test whether the two selected pairs stay associated."""
    counts = defaultdict(Counter)
    for seed in SEEDS:
        products = dictionary(seed)[2]
        pairs = list(combinations(range(len(products)), 2))
        scores = (products[np.array(pairs)].sum(axis=1) @ products.T).reshape(-1, 2, 6)
        for rule in RULES:
            result = (paired(scores)[1] if rule == "linked" else
                      alternate(scores, scores, gradual=rule == "gradual")[1])
            for (a, b), selected in zip(pairs, result):
                if a // 6 == b // 6 or a % 6 == b % 6:
                    continue
                chosen = set(np.flatnonzero(selected))
                counts[rule]["trials"] += 1
                counts[rule]["exact"] += int(chosen == {a, b})
                counts[rule]["unsupported"] += int(bool(chosen - {a, b}))
    return dict(counts)


def grade(inputs, output):
    from .step5_evaluation import reference_paths

    saved = read_jsonl(inputs / "step5_resonator" / "predictions.jsonl")
    original = {(p["id"], p["seed"]): p["winners"] for p in saved}
    keys, passing = reference_paths(inputs / "edge_chain_choices", {i for i, _ in original})
    answers = {("original", i): k for i, k in keys.items()}
    for source in ("position", "direction"):
        folder, prefix = SOURCES[source]
        for k in read_jsonl(inputs / folder / (prefix + "answers.jsonl")):
            answers[source, k["id"]] = k
    pred = read_jsonl(output / "predictions.jsonl")
    index = {(p["source"], p["id"], p["seed"], p["evidence"], p["rule"]): p for p in pred}
    expected = {(src, i, s, v, r) for src, i in answers for s in SEEDS for v in EVIDENCE for r in RULES}
    if set(index) != expected or len(index) != len(pred):
        raise ValueError("Missing or duplicate predictions")
    for (i, s), choice in original.items():
        if index["original", i, s, "step5", "hard"]["choice"] != choice:
            raise ValueError(f"Step 5 replay changed for {i}, seed {s}")

    def passes(choices, valid):
        return bool(choices) and set(choices) <= valid

    def tip(choices):
        return "".join(sorted({name[0] for name in choices}))

    totals, per_animal = defaultdict(Counter), defaultdict(Counter)
    worlds = defaultdict(list)
    for (src, i, s, variant, rule), p in index.items():
        k = answers[src, i]
        selected = p["choice"]
        if "arc" not in k:
            worlds[src, variant, rule, k.get("condition", "present"), s, k["pair"]].append(
                (tip(selected), k["correct"], selected))
            continue
        valid = passing[i]
        ref = index[src, i, s, "step5", "hard"]["choice"]
        ok = passes(selected, valid)
        old = passes(ref, valid)
        stats = Counter(runs=1, tip=int(tip(selected) == k["correct"]), passes=int(ok),
                        gains=int(ok and not old), losses=int(old and not ok),
                        order_changes=int(selected != p["reverse"]),
                        reverse_passes=int(passes(p["reverse"], valid)),
                        changed_tip=int({p["early"], tip(selected)} == {"A", "B"}),
                        ties=int(len(selected) > 1), unresolved=int(not selected))
        if rule == "linked":
            # Do not break a tie by silently allowing one method more guesses.
            if len(p["branches"]) == len(p["best_two"]) == 2:
                branch = bool(set(p["branches"]) & valid)
                best = bool(set(p["best_two"]) & valid)
                stats.update(two_guesses=1, any_branch_passes=int(branch), any_top_two_passes=int(best),
                             only_branches=int(branch and not best), only_top_two=int(best and not branch))
        totals[variant, rule].update(stats)
        per_animal[variant, rule, k["animal"], s].update(stats)

    pairs = defaultdict(Counter)
    for (src, variant, rule, condition, seed, pair), group in worlds.items():
        if len(group) != 2 or {k for _, k, _ in group} != {"A", "B"}:
            raise ValueError(f"Expected opposite answers in a pair: {pair}")
        if condition == "erased" and group[0][2] != group[1][2]:
            raise ValueError("Identical erased inputs yielded different answers")
        pairs[src, variant, rule, condition].update(
            pairs=1, both_correct=int(all(choice == correct for choice, correct, _ in group)),
            switches=int({choice for choice, _, _ in group} == {"A", "B"}))
    write_csv(output / "portraits.csv",
              [dict(evidence=v, rule=r, **c) for (v, r), c in totals.items()])
    write_csv(output / "by_animal.csv",
              [dict(evidence=v, rule=r, animal=a, seed=s, **c) for (v, r, a, s), c in per_animal.items()])
    write_csv(output / "controls.csv", [dict(source=src, evidence=v, rule=r, condition=cond, **c)
                                       for (src, v, r, cond), c in pairs.items()])
    save_json(output / "checks.json", dict(step5_matches=len(original), predictions=len(pred),
              identical_erased_choices=True, different_tip_and_bend_mixtures=mixtures(),
              gradual_scales=SCALES, rounds_before_extra_cues=DELAY))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/pre_step6")
    parser.add_argument("--stage", choices=("predict", "grade", "all"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("predict", "all"):
        predict(args.inputs, args.output)
    if args.stage in ("grade", "all"):
        grade(args.inputs, args.output)
