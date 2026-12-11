"""Replay arc integration, quadratic candidates, and guide comparisons on natural gaps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

from contour_models.local_curve_vsa import (
    CURVATURE_SCALE, HEADING_SCALE, local_curve_features, smoothed_chain_samples,
)
from .edge_chain_choices import quadratic_join, read_jsonl, walk, write_jsonl
from .make_outline_benchmark import ROOT
from .matched_chain_scores import MatchedScores, SCORERS, SEEDS, local_match_length, local_match_windows
from .pre_step5_shapes import halves
from .step5_resonator import save_json
from .tangent_comparison import candidate_winners, grade, trace_candidates, trial_trace_options


DIMENSION = 512
INTERVALS = 512
SLOT_POSITIONS = np.arange(1, 8) / 8
MODES = ("eight_intervals", "spline_slots", "spline_pointwise", "integrated", "random_position")
GUIDES = ("reflection", "quadratic_guide")


def spline_features(points, positions):
    """Evaluate scaled unit heading and signed curvature at fractions of smoothed length."""
    smoothed, length = smoothed_chain_samples(points)
    if not length:
        raise ValueError("A local comparison needs a positive length")
    spline = CubicSpline(np.linspace(0, 1, len(smoothed)), smoothed, bc_type="natural")
    # The original distance parameter need not be proportional to distance after smoothing.
    # Invert a dense cumulative-length table, with 32 chords per spline segment.
    parameter = np.linspace(0, 1, 32 * (len(smoothed) - 1) + 1)
    steps = np.linalg.norm(np.diff(spline(parameter), axis=0), axis=1)
    distance = np.r_[0., np.cumsum(steps)]
    u = np.interp(positions * distance[-1], distance, parameter)
    velocity = spline(u, 1)
    acceleration = spline(u, 2)
    speed = np.linalg.norm(velocity, axis=1)
    if np.any(speed < 1e-12):
        raise ValueError("Undefined tangent on the fitted arc")
    turn = velocity[:, 0] * acceleration[:, 1] - velocity[:, 1] * acceleration[:, 0]
    heading = velocity / speed[:, None]
    curvature = turn / speed**3
    return np.column_stack((heading / HEADING_SCALE, curvature / CURVATURE_SCALE))


class ArcComparison(MatchedScores):
    """Use matching weights, phases and tip scores across all bend scorers."""

    def __init__(self, intervals=INTERVALS):
        super().__init__(dim=DIMENSION)
        if intervals < 2 or intervals % 2:
            raise ValueError("A nested integration check needs an even number of intervals")
        self.grid = np.linspace(0, 1, intervals + 1)
        self.weights = np.concatenate([curve.projection for curve in self.curves], axis=1)
        self.phases = np.concatenate([curve.phase for curve in self.curves])
        # Draw once per codebook from a stream independent of geometry and tip codes.
        self.random_t = np.concatenate([np.random.default_rng([s, 827]).random(DIMENSION)
                                        for s in SEEDS])
        # Evaluate i/8 exactly, even if the numerical integration grid misses those points.
        self.positions_to_measure = np.r_[self.grid, SLOT_POSITIONS, self.random_t]

    def random_codes(self, features):
        """The same t_d is shared by all arcs at coordinate d, including the two guides."""
        projection = np.einsum("ij,ji->i", features, self.weights)
        return np.sqrt(2 / DIMENSION) * np.cos(projection + self.phases).reshape(len(SEEDS), DIMENSION)

    def pointwise_scores(self, guide, proposal):
        """Multiply at equal positions first. Each row still corresponds to one t."""
        direct = np.exp(-.5 * np.square(guide - proposal).sum(axis=1))
        left = np.einsum("ij,jk->ik", guide, self.weights)
        right = np.einsum("ij,jk->ik", proposal, self.weights)
        left += self.phases
        right += self.phases
        np.cos(left, out=left)
        np.cos(right, out=right)
        left *= right
        fourier = 2 * left.reshape(len(guide), len(SEEDS), DIMENSION).mean(axis=2)
        return np.column_stack((direct, fourier))

    def compare_end(self, chain, half):
        guide, proposal = local_match_windows(chain, half)
        baseline = self.curves_by_order(local_curve_features(guide), local_curve_features(proposal),
                                        [np.arange(7)])[0]
        a = spline_features(guide, self.positions_to_measure)
        b = spline_features(proposal, self.positions_to_measure)
        grid_end = len(self.grid)
        slots_end = grid_end + len(SLOT_POSITIONS)
        slots = slice(grid_end, slots_end)
        # Keep the original sign patterns and unit normalization for the geometry control.
        spline_slots = self.curves_by_order(a[slots], b[slots], [np.arange(7)])[0]
        # Here only the averaging rule differs: seven interior samples vs the full arc.
        local = self.pointwise_scores(a[:slots_end], b[:slots_end])
        spline_pointwise = local[slots].mean(axis=0)
        grid_scores = local[:grid_end]
        integrated = trapezoid(grid_scores, self.grid, axis=0)
        coarse = trapezoid(grid_scores[::2], self.grid[::2], axis=0)
        random = (self.random_codes(a[slots_end:]) * self.random_codes(b[slots_end:])).sum(axis=1)
        # Both continuous methods target the same direct integral. The 2/D scaling
        # is already included, so the random codes receive no further normalization.
        return np.stack((baseline, spline_slots, spline_pointwise, integrated,
                         np.r_[integrated[0], random], coarse))


def predict_trial(trial, image, model, *, include_quadratic=False):
    proximity, _, traces = trial_trace_options(trial, image, model)
    menus = {mode: [] for mode in (*MODES, "coarse")}
    start_only_menu = []
    cache = {}
    for label, i, j, shape, path in trace_candidates(traces, include_quadratic=include_quadratic):
        ends = []
        for chain, half in zip((traces["anchor"][i], traces[label][j]), halves(path)):
            # Several trace pairs can propose the identical straight or bowed path.
            key = (chain.tobytes(), half.tobytes())
            if key not in cache:
                cache[key] = model.compare_end(chain, half)
            ends.append(cache[key])
        bends = (ends[0] + ends[1]) / 2
        scores = (proximity[label] + bends) / 3
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite score on {trial['id']}")
        candidate = dict(destination=label, anchor_trace=i, target_trace=j, shape=shape, path=path.tolist())
        for mode, bend, score in zip(menus, bends, scores, strict=True):
            menus[mode].append({**candidate, "bend": bend.tolist(), "scores": score.tolist()})
        if include_quadratic:
            row = menus["integrated"][-1]
            if shape == "quadratic":
                # Keep the candidate and proximity fixed while dropping its destination match.
                start_bend = ends[0][MODES.index("integrated")]
                start_scores = (proximity[label] + start_bend) / 3
                row = {**row, "bend": start_bend.tolist(), "scores": start_scores.tolist()}
            start_only_menu.append(row)

    winners = {mode: candidate_winners(rows) for mode, rows in menus.items()}
    if include_quadratic:
        augmented = menus["integrated"]
        baseline = [row for row in augmented if row["shape"] != "quadratic"]
        records = [
            dict(id=trial["id"], mode="integrated", candidates=baseline,
                 winners=candidate_winners(baseline)),
            dict(id=trial["id"], mode="integrated_with_quadratic", candidates=augmented,
                 winners=winners["integrated"]),
            dict(id=trial["id"], mode="integrated_with_start_only_quadratic", candidates=start_only_menu,
                 winners=candidate_winners(start_only_menu)),
        ]
    else:
        records = [dict(id=trial["id"], mode=mode, candidates=menus[mode], winners=winners[mode])
                   for mode in MODES]
    differences = np.abs(np.array([c["bend"] for c in menus["integrated"]])
                         - np.array([c["bend"] for c in menus["coarse"]]))
    check = dict(id=trial["id"], candidates=len(menus["integrated"]),
                 max_change_direct=float(differences[:, 0].max()),
                 max_change_fourier=float(differences[:, 1:].max()),
                 changed_winners={menu: [name for name, fine, coarse in zip(
                     SCORERS, winners["integrated"][menu], winners["coarse"][menu]) if fine != coarse]
                     for menu in ("joint", "A", "B")})
    return records, check


def compare_guide_end(chain, half_path, quadratic, model):
    """Integrate both guide comparisons over the same distance from this tip."""
    length = local_match_length(chain, half_path)
    if quadratic is not None:
        length = min(length, np.linalg.norm(np.diff(quadratic, axis=0), axis=1).sum())
    reflected, proposed = local_match_windows(chain, half_path, max_length=length)
    candidate_features = spline_features(proposed, model.grid)
    reflected_features = spline_features(reflected, model.grid)
    reflected_scores = model.pointwise_scores(reflected_features, candidate_features)
    reflection = trapezoid(reflected_scores, model.grid, axis=0)
    if quadratic is None:
        return np.stack((reflection, reflection)), length

    quadratic_window = walk(quadratic, np.linspace(0, length, len(proposed)))
    quadratic_features = spline_features(quadratic_window, model.grid)
    quadratic_scores = model.pointwise_scores(quadratic_features, candidate_features)
    return np.stack((reflection, trapezoid(quadratic_scores, model.grid, axis=0))), length


def predict_guide_trial(trial, image, model):
    """Score the same candidate paths against reflected and quadratic guides."""
    proximity, _, traces = trial_trace_options(trial, image, model)
    menus = {guide: [] for guide in GUIDES}
    # Generate one guide for each starting trace and destination location.
    quadratics = {(label, i): quadratic_join(anchor, traces[label][0][0], max_departure_angle=None)
                  for label in "AB" for i, anchor in enumerate(traces["anchor"])}
    cache = {}
    for label, i, j, shape, path in trace_candidates(traces):
        quadratic = quadratics[label, i]
        guide_ends = (None, None) if quadratic is None else (quadratic, quadratic[::-1])
        chains = (traces["anchor"][i], traces[label][j])
        ends, lengths = [], []
        for chain, half_path, guide in zip(chains, halves(path), guide_ends, strict=True):
            guide_key = None if guide is None else guide.tobytes()
            key = (chain.tobytes(), half_path.tobytes(), guide_key)
            if key not in cache:
                cache[key] = compare_guide_end(chain, half_path, guide, model)
            end_scores, length = cache[key]
            ends.append(end_scores)
            lengths.append(float(length))

        bends = (ends[0] + ends[1]) / 2
        scores = (proximity[label] + bends) / 3
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite guide score on {trial['id']}")
        candidate = dict(destination=label, anchor_trace=i, target_trace=j, shape=shape,
                         path=path.tolist(), window_lengths=lengths, quadratic_fallback=quadratic is None)
        for index, (mode, bend, score) in enumerate(zip(GUIDES, bends, scores, strict=True)):
            menus[mode].append({**candidate, "bend": bend.tolist(), "scores": score.tolist(),
                                "end_scores": [end[index].tolist() for end in ends]})
    return [dict(id=trial["id"], mode=mode, candidates=menu, winners=candidate_winners(menu))
            for mode, menu in menus.items()]


def run(source, output, *, include_quadratic=False, compare_guides=False):
    if include_quadratic and compare_guides:
        raise ValueError("Choose either quadratic candidates or the guide comparison")
    predictor = predict_guide_trial if compare_guides else partial(predict_trial, include_quadratic=include_quadratic)
    trials = read_jsonl(source / "trials.jsonl")
    model = ArcComparison()
    with np.load(source / "images.npz") as images:
        if len(trials) != len(images.files) or {t["id"] for t in trials} != set(images.files):
            raise ValueError("Public trial and image IDs must agree")
        rasters = [images[t["id"]] for t in trials]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(predictor, trial, image, model) for trial, image in zip(trials, rasters)]
        results = [job.result() for job in jobs]
    output.mkdir(parents=True, exist_ok=True)
    batches = results if compare_guides else [records for records, _ in results]
    write_jsonl(output / "predictions.jsonl", [row for records in batches for row in records])
    if not compare_guides:
        save_json(output / "integration_check.json", dict(
            intervals=INTERVALS, comparison_intervals=INTERVALS // 2, dimension=DIMENSION, seeds=list(SEEDS),
            spline_slot_fractions=SLOT_POSITIONS.tolist(),
            trials=[check for _, check in results]))
    # Only now may the grader open the held-out answers.
    grade(source, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/step6_plain_natural")
    parser.add_argument("--output", type=Path)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--include-quadratic", action="store_true",
                            help="Compare the original menu with two-sided and start-only quadratic scoring.")
    experiment.add_argument("--compare-guides", action="store_true",
                            help="Compare reflected and quadratic guides on the same candidate joins.")
    args = parser.parse_args()
    output_name = "continuous_arc"
    if args.compare_guides:
        output_name = "quadratic_guide_comparison"
    elif args.include_quadratic:
        output_name = "quadratic_joins"
    output = args.output or ROOT / "outputs" / output_name
    run(args.source, output, include_quadratic=args.include_quadratic, compare_guides=args.compare_guides)
