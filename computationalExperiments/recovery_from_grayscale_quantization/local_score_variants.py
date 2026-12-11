"""Compare positional tolerance and endpoint weighting on natural contour gaps."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from contour_models.local_curve_vsa import LocalCurveVSA, local_curve_features, soft_curve_similarity
from .edge_chain_choices import read_jsonl, write_jsonl
from .make_outline_benchmark import ROOT, write_csv
from .matched_chain_scores import MatchedScores, SCORERS, SEEDS, local_match, local_match_length
from .pre_step5_shapes import halves
from .step5_resonator import save_json
from .tangent_comparison import candidate_winners, grade, score_trial, trace_candidates, trial_trace_options


POSITION_WIDTH = .5
DIMENSION = 512
PIXEL_TOLERANCE = 1e-9


class SoftPositionScores(MatchedScores):
    """Keep endpoint scoring fixed and replace only the arc comparison."""

    def __init__(self):
        super().__init__(dim=DIMENSION)
        self.curves = [LocalCurveVSA(dim=DIMENSION, seed=seed, position_width=POSITION_WIDTH)
                       for seed in SEEDS]

    def curves_by_order(self, visible, proposed, permutations):
        codes = [model.encode_features(proposed) for model in self.curves]
        result = []
        for order in permutations:
            measured = visible[order]
            direct = soft_curve_similarity(measured, proposed, POSITION_WIDTH)
            vectors = [model.encode_features(measured) @ code for model, code in zip(self.curves, codes)]
            result.append([direct, *vectors])
        return np.asarray(result)


def control_curves(length, sign):
    """The same endpoints with two opposite bends moved or replaced in the interior."""
    t = np.linspace(0., 1., 257)

    def path(center1, center2, amplitude=1):
        first = np.maximum(1 - ((t - center1) / .18) ** 2, 0.) ** 3
        second = np.maximum(1 - ((t - center2) / .18) ** 2, 0.) ** 3
        y = sign * amplitude * (.11 * length) * (first - .85 * second)
        return np.column_stack((length * t, y))

    return {
        "aligned": path(.30, .65),
        "shifted_earlier": path(.30 - .0625, .65 - .0625),
        "shifted_later": path(.30 + .0625, .65 + .0625),
        "shifted_farther": path(.30 + .125, .65 + .125),
        "swapped": path(.65, .30),
        "shallower": path(.30, .65, amplitude=.45),
        "straight": path(.30, .65, amplitude=0),
    }


def position_controls(output, models):
    rows = []
    for length, sign in product((36, 52, 72), (-1, 1)):
        curves = control_curves(length, sign)
        reference = local_curve_features(curves["aligned"])
        for label, curve in curves.items():
            observed = local_curve_features(curve)
            for kernel, model in models.items():
                scores = model.curves_by_order(reference, observed, [np.arange(len(reference))])[0]
                rows.append(dict(length=length, sign=sign, variant=label, kernel=kernel,
                                 **dict(zip(SCORERS, scores))))
    write_csv(output / "controls.csv", rows)

    summary = []
    variants = {row["variant"]: None for row in rows}
    for kernel, label in product(models, variants):
        selected = [row for row in rows if (row["kernel"], row["variant"]) == (kernel, label)]
        direct = np.asarray([row["direct"] for row in selected])
        vectors = np.asarray([[row[scorer] for scorer in SCORERS[1:]] for row in selected])
        summary.append(dict(kernel=kernel, variant=label, controls=len(selected),
                            direct_mean=float(direct.mean()), vsa_mean=float(vectors.mean()),
                            vsa_mean_absolute_error=float(np.abs(vectors - direct[:, None]).mean())))
    return summary


def compare_natural_positions(source, output, models):
    """Score the frozen natural trials from public inputs before reading the answers."""
    output.mkdir(exist_ok=True)
    trials = read_jsonl(source / "trials.jsonl")

    def predictions(images):
        for trial in trials:
            image = images[trial["id"]]
            comparisons = [score_trial(trial, image, model) for model in models.values()]
            for records in zip(*comparisons, strict=True):
                # The positional change belongs to the scorer, not the candidate generator.
                first = records[0]
                candidates = [[{k: v for k, v in candidate.items() if k != "scores"}
                               for candidate in record["candidates"]] for record in records]
                if any(record["mode"] != first["mode"] or record["traces"] != first["traces"]
                       or paths != candidates[0] for record, paths in zip(records, candidates)):
                    raise ValueError("Scorers must compare the same traces and paths")
                for kernel, record in zip(models, records):
                    yield {**record, "mode": f"{kernel}_{record['mode']}"}

    with np.load(source / "images.npz") as images:
        if len(trials) != len(images.files) or {trial["id"] for trial in trials} != set(images.files):
            raise ValueError("Public trial and image IDs must agree")
        write_jsonl(output / "predictions.jsonl", predictions(images))
    grade(source, output)


def run_position_tolerance(source, output):
    output.mkdir(parents=True, exist_ok=True)
    models = {"exact": MatchedScores(dim=DIMENSION), "half_slot": SoftPositionScores()}
    summary = position_controls(output, models)
    compare_natural_positions(source, output / "natural_gaps", models)
    save_json(output / "summary.json", dict(position_width_slots=POSITION_WIDTH,
                                             dimension=DIMENSION, seeds=list(SEEDS), controls=summary))


def bend_scores(start, end, start_length, end_length, gap):
    """Return the coverage gate and the three bend scores per codebook."""
    equal = (start + end) / 2
    total_length = start_length + end_length
    covered = bool(total_length > 0 and gap <= total_length + PIXEL_TOLERANCE)
    if not covered:
        return covered, dict(equal=equal, literal=equal, normalized=equal)
    normalized = (start_length * start + end_length * end) / total_length
    return covered, dict(equal=equal, literal=normalized / 2, normalized=normalized)


def weighted_predictions_for_trial(trial, image, model):
    proximity, _, traces = trial_trace_options(trial, image, model)
    gaps = {label: np.linalg.norm(traces["anchor"][0][0] - traces[label][0][0]) for label in "AB"}
    candidates = {mode: [] for mode in ("equal", "literal", "normalized")}
    for label, i, j, shape, path in trace_candidates(traces):
        start, end = traces["anchor"][i], traces[label][j]
        first, second = halves(path)
        start_length = local_match_length(start, first)
        end_length = local_match_length(end, second)
        similarities = (local_match(start, first, model, True)[0], local_match(end, second, model, True)[0])
        covered, scores = bend_scores(*similarities, start_length, end_length, gaps[label])
        candidate = dict(destination=label, anchor_trace=i, target_trace=j, shape=shape, path=path.tolist(),
                         gap_px=float(gaps[label]), start_length_px=float(start_length),
                         end_length_px=float(end_length), covered=covered)
        for mode, bend in scores.items():
            score = (proximity[label] + bend) / 3
            candidates[mode].append({**candidate, "scores": score.tolist()})

    for mode, rows in candidates.items():
        yield dict(id=trial["id"], mode=mode, candidates=rows, winners=candidate_winners(rows))


def weighted_coverage(records):
    baseline = [record for record in records if record["mode"] == "equal"]
    candidates = [candidate for r in baseline for candidate in r["candidates"]]

    def unequal(candidate):
        return abs(candidate["start_length_px"] - candidate["end_length_px"]) > PIXEL_TOLERANCE

    return dict(trials=len(baseline), candidates=len(candidates),
                covered=sum(c["covered"] for c in candidates),
                covered_unequal=sum(c["covered"] and unequal(c) for c in candidates),
                trials_with_covered=sum(any(c["covered"] for c in r["candidates"]) for r in baseline),
                trials_with_covered_unequal=sum(any(c["covered"] and unequal(c) for c in r["candidates"])
                                               for r in baseline),
                gap_definition="Euclidean distance between the supplied tips, in pixels",
                length_definition="Minimum of 10 pixels, visible trace length, and candidate half length",
                gate_tolerance_px=PIXEL_TOLERANCE)


def run_endpoint_weighting(source, output):
    trials = read_jsonl(source / "trials.jsonl")
    model = MatchedScores()
    with np.load(source / "images.npz") as images:
        if len(trials) != len(images.files) or {trial["id"] for trial in trials} != set(images.files):
            raise ValueError("Public trial and image IDs must agree")
        predictions = [prediction for trial in trials
                       for prediction in weighted_predictions_for_trial(trial, images[trial["id"]], model)]
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "predictions.jsonl", predictions)
    save_json(output / "coverage.json", weighted_coverage(predictions))
    grade(source, output)


if __name__ == "__main__":
    experiments = {
        "position-tolerance": (run_position_tolerance, "soft_arc_position"),
        "endpoint-weighting": (run_endpoint_weighting, "endpoint_weighted_bends"),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=experiments)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/step6_plain_natural")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run, default_folder = experiments[args.experiment]
    run(args.source, args.output or ROOT / "outputs" / default_folder)
