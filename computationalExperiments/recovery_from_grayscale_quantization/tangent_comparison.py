"""Compare all visible traces at each supplied tip on the frozen natural gaps."""
from collections import defaultdict
from itertools import product

import numpy as np

from .edge_chain_choices import grade_path, quadratic_join, read_jsonl, write_jsonl
from .make_outline_benchmark import write_csv
from .matched_chain_scores import MatchedScores, SCORERS
from .plain_gaps import visible_chains
from .pre_step5_shapes import candidate_paths, path_bend_scores
from .step5_resonator import save_json


def traces_at(runs, tip):
    """Keep distinct visible traces at the exact supplied pixel."""
    return list({tuple(run.ravel()): run for run in runs if np.array_equal(run[0], tip)}.values())


def trial_trace_options(trial, image, model):
    supplied = {label: np.asarray(trial[label]) for label in ("anchor", "A", "B")}
    positions = {label: chain[0] for label, chain in supplied.items()}
    offsets = {label: positions["anchor"] - positions[label] for label in "AB"}
    scale = np.mean([np.linalg.norm(offset) for offset in offsets.values()])
    proximity = {label: model.positions(offset / scale) for label, offset in offsets.items()}
    runs = visible_chains(image)
    original = {label: [chain] for label, chain in supplied.items()}
    visible = {label: traces_at(runs, tip) for label, tip in positions.items()}
    if not all(visible.values()):
        raise ValueError(f"{trial['id']} has a supplied tip without an extracted trace")
    return proximity, original, visible


def trace_candidates(traces, *, include_quadratic=False):
    """Yield each distinct trace pairing and the paths it can propose."""
    for label in "AB":
        for (i, anchor), (j, target) in product(enumerate(traces["anchor"]), enumerate(traces[label])):
            for shape, path in candidate_paths(anchor, target, allow_missing_cubic=True):
                yield label, i, j, shape, path
            if include_quadratic:
                path = quadratic_join(anchor, target[0])
                if path is not None:
                    yield label, i, j, "quadratic", path


def candidate_winners(candidates):
    """Rank the same score columns in either destination menu or jointly."""
    scores = np.array([c["scores"] for c in candidates])
    labels = np.array([c["destination"] for c in candidates])
    winners = {}
    for menu in ("A", "B", "joint"):
        eligible = np.arange(len(labels)) if menu == "joint" else np.flatnonzero(labels == menu)
        values = scores[eligible]
        at_maximum = np.abs(values - values.max(axis=0)) <= 1e-8
        winners[menu] = [eligible[at_maximum[:, column]].tolist() for column in range(len(SCORERS))]
    return winners


def score_trial(trial, image, model):
    proximity, original, visible = trial_trace_options(trial, image, model)
    for mode, traces in (("supplied", original), ("all_visible", visible)):
        candidates = []
        for label, i, j, shape, path in trace_candidates(traces):
            bend = path_bend_scores(traces["anchor"][i], traces[label][j], path, model)
            score = (proximity[label] + bend) / 3
            candidates.append(dict(destination=label, anchor_trace=i, target_trace=j,
                                   shape=shape, path=path.tolist(), scores=score.tolist()))
        yield dict(id=trial["id"], mode=mode, traces={k: [r.tolist() for r in v] for k, v in traces.items()},
                   candidates=candidates, winners=candidate_winners(candidates))


def grade(source, output):
    keys = {row["id"]: row for row in read_jsonl(source / "answers.jsonl")}
    predictions = read_jsonl(output / "predictions.jsonl")
    rows = []
    for record in predictions:
        key = keys[record["id"]]
        candidates, winners = record["candidates"], record["winners"]
        correct = key["correct"]
        available = {i for i, candidate in enumerate(candidates) if candidate["destination"] == correct
                     and grade_path(np.asarray(candidate["path"]), key["arc"])[1]}
        for column, scorer in enumerate(SCORERS):
            conditional = set(winners[correct][column])
            joint = set(winners["joint"][column])
            rows.append(dict(id=record["id"], animal=key["animal"], mode=record["mode"], scorer=scorer,
                             correct=correct, available=int(bool(available)),
                             correct_tip=int(all(candidates[i]["destination"] == correct for i in joint)),
                             conditional_pass=int(conditional <= available), joint_pass=int(joint <= available),
                             joint_any_pass=int(bool(joint & available)),
                             joint_winners="|".join(str(i) for i in sorted(joint))))
    write_csv(output / "graded_trials.csv", rows)
    totals = defaultdict(lambda: defaultdict(int))
    for row in rows:
        family = "direct" if row["scorer"] == "direct" else "vsa"
        counts = totals[row["mode"], family]
        counts["runs"] += 1
        for metric in ("available", "correct_tip", "conditional_pass", "joint_pass", "joint_any_pass"):
            counts[metric] += row[metric]
    save_json(output / "summary.json", [
        dict(mode=mode, scorer=family, **counts) for (mode, family), counts in totals.items()
    ])


def compare_tangents(source):
    """Rank from the displayed pixels and supplied positions, then grade the saved choices."""
    output = source / "tangent_comparison"
    output.mkdir(exist_ok=True)
    trials = read_jsonl(source / "trials.jsonl")
    model = MatchedScores()
    with np.load(source / "images.npz") as images:
        if len(trials) != len(images.files) or {row["id"] for row in trials} != set(images.files):
            raise ValueError("Public trial and image IDs must agree")
        write_jsonl(output / "predictions.jsonl", (
            prediction for trial in trials for prediction in score_trial(trial, images[trial["id"]], model)
        ))
    grade(source, output)
    from .step6_examples import plot_tangent_comparison
    plot_tangent_comparison(source, output)
