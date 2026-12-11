"""Use natural losses first. Keep previously masked plain controls in a separate experiment."""
import argparse
from pathlib import Path

import numpy as np

from contour_models.contour_competition import alternate, paired
from .edge_chain_choices import read_jsonl, write_jsonl
from .make_outline_benchmark import ROOT
from .matched_chain_scores import MatchedScores, SEEDS
from .plain_gaps import prepare
from .pre_step5_binding import NAMES, dictionary, pack_scores
from .pre_step5_shapes import candidate_paths, halves, path_bend_scores
from .pre_step6 import long_match, names
from .step5_evaluation import reference_paths
from .step5_resonator import decode
from .step6_evaluation import baselines, grade_predictions, save_summary
from .step6_prior import predict_groups, public_features


def chain_features(trial, model):
    """Use only the three supplied visible chains, with no disk or hidden geometry."""
    anchor, a, b = (np.asarray(trial[k]) for k in ("anchor", "A", "B"))
    # One common spatial scale, symmetric under exchanging A and B.
    scale = np.mean([np.linalg.norm(t[0] - anchor[0]) for t in (a, b)])
    enough = all(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() >= 15 for c in (anchor, a, b))
    tips, bends, frozen = [], [], []
    for target in (a, b):
        proximity = model.positions((anchor[0] - target[0]) / scale)[1:]
        local, longer = [], []
        for _, path in candidate_paths(anchor, target):
            left, right = halves(path)
            local.append(path_bend_scores(anchor, target, path, model)[1:])
            longer.append(((long_match(anchor, left, model) + long_match(target, right, model)) / 2)[1:]
                          if enough else np.zeros_like(proximity))
        local, longer = np.array(local).T, np.array(longer).T
        # No disk-defined return route or detached-stroke evidence is provided.
        zero = np.zeros_like(proximity)
        tips.append(np.stack((proximity, local.mean(1), local.max(1), zero, longer.mean(1), zero), -1))
        bends.append(np.stack((local, longer), -1))
        frozen.append((proximity[:, None] + local) / 3)
    return tuple(np.stack(values, axis=1) for values in (tips, bends, frozen))


def fixed_rules(trials, frozen):
    rows = []
    for s in SEEDS:
        tips, shapes, products = dictionary(s)
        scores = frozen[:, s].reshape(len(trials), len(NAMES))
        centered, _, vectors = pack_scores(scores, products)
        table = vectors @ products.T
        if not np.allclose(table, centered, rtol=0, atol=1e-10):
            raise ValueError("The vector failed to reproduce the same scores")
        table = table.reshape(-1, 2, 6)
        branches, exhaustive = paired(table)
        _, gradual = alternate(table, table, gradual=True)
        for j, t in enumerate(trials):
            hard = decode(vectors[j], tips, shapes)
            rows.append(dict(id=t["id"], seed=s, step5=hard["winners"], gradual=names(gradual[j]),
                             exhaustive=names(exhaustive[j]), frozen_pair=names(branches[j])))
    return rows


def predict_natural(output):
    trials = read_jsonl(output / "trials.jsonl")
    model = MatchedScores()
    features = [chain_features(t, model) for t in trials]
    tip, bend, frozen = (np.stack(group) for group in zip(*features))
    write_jsonl(output / "fixed.jsonl", fixed_rules(trials, frozen))
    records = read_jsonl(output / "answers.jsonl")
    if any(k["view"] != "plain" for k in records):
        raise ValueError("Natural gap experiment requires uniform backgrounds")
    predict_groups(trials, tip, bend, frozen, records, output)


def grade_natural(output):
    ids = {t["id"] for t in read_jsonl(output / "trials.jsonl")}
    keys, passing = reference_paths(output, ids)
    fixed = {(p["id"], p["seed"]): p for p in read_jsonl(output / "fixed.jsonl")}
    rows = grade_predictions(keys, passing, fixed, output, {k["animal"] for k in keys.values()})
    for row in rows:
        k = keys[row["id"]]
        row.update(cutoff=k["cutoff"], background=k["background"], flat=k["flat"], lost=k["lost"])
    save_summary(rows, output)
    from .step6_examples import plot_plain_examples
    plot_plain_examples(output, rows)
    return rows


def masked_control(inputs, output):
    """Refit on the original plain subset only. Never draw another mask or pool the two sets."""
    source = inputs / "edge_chain_choices"
    trials = read_jsonl(source / "trials.jsonl")
    keys, valid = reference_paths(source, {t["id"] for t in trials})
    records = [k for k in keys.values() if k.get("view") == "plain" and "arc" in k]
    selected = {k["id"]: valid[k["id"]] for k in records}
    if len(selected) != 27:
        raise ValueError("Expected the original 27 plain masked gaps")
    indices = [j for j, t in enumerate(trials) if t["id"] in selected]
    # Frozen scores are per trial. Filter before learning any parameters.
    tip, bend, frozen = public_features(inputs, trials)
    predict_groups([trials[j] for j in indices], tip[indices], bend[indices], frozen[indices], records, output)
    rows = grade_predictions(keys, selected, baselines(inputs, selected), output, {k["animal"] for k in records})
    save_summary(rows, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/step6_plain_natural")
    parser.add_argument("--stage", choices=("prepare", "predict", "grade", "all", "compare-tangents"),
                        default="all")
    parser.add_argument("--masked-control", action="store_true",
                        help="Also refit on the old 27 plain masked trials in a separate folder.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("prepare", "all"):
        prepare(args.output)
    if args.stage in ("predict", "all"):
        predict_natural(args.output)
    if args.stage in ("grade", "all"):
        grade_natural(args.output)
    if args.stage == "compare-tangents":
        from .tangent_comparison import compare_tangents
        compare_tangents(args.output)
    if args.masked_control:
        control = args.output / "masked_control"
        control.mkdir(exist_ok=True)
        masked_control(ROOT / "outputs", control)
