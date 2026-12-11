"""Build matched natural-gap controls and calibrate when to leave a gap open."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .continuous_arc import ArcComparison, predict_trial
from .edge_chain_choices import bridge, grade_path, read_jsonl, similar_options, walk, write_jsonl
from .make_animal_face_stimuli import prepare_face
from .make_outline_benchmark import ROOT, SOURCES, write_csv
from .plain_gaps import visible_chains
from .step5_resonator import save_json
from .tangent_comparison import SCORERS, candidate_winners


DISTANCE_PENALTY = 0.00025
PILOT_THRESHOLD = 0.30
ORIGINAL = "join_available"
CONTROL = "no_valid_tip"


def source_outline(animal, sources=SOURCES):
    """Return the same cutout silhouette used to construct the natural-gap trials."""
    alpha = np.asarray(prepare_face(sources / f"{animal}.png"))[..., 1]
    contours, _ = cv2.findContours((alpha >= 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError(f"No outline for source animal {animal}")
    return max(contours, key=cv2.contourArea)[:, 0, :]


def _off_outline(chain, outline_tree):
    distances = outline_tree.query(walk(chain, np.arange(7)))[0]
    return distances[0] >= 3 and np.count_nonzero(distances <= 2) <= 1, float(distances[0])


def matched_open_trial(trial, answer, image, outline):
    """Replace the true tip with a similar visible distractor.

    Geometry lists give tip distance in pixels, then departure and arrival angles in degrees.
    """
    if trial["id"] != answer["id"] or answer["correct"] not in ("A", "B"):
        raise ValueError("The source trial and answer must agree on the trial ID and destination labels")
    replaced = answer["correct"]
    preserved = "B" if replaced == "A" else "A"
    anchor, reference, distractor = (np.asarray(trial[label]) for label in ("anchor", replaced, preserved))
    control_id = f"{trial['id']}_open"
    audit = dict(source_id=trial["id"], control_id=control_id, animal=answer["animal"],
                 replaced_label=replaced, preserved_label=preserved)
    reference_join = bridge(anchor, reference)
    distractor_join = bridge(anchor, distractor)
    if reference_join is None or distractor_join is None:
        return None, {**audit, "status": "original_bridge_ineligible"}
    _, reference_geometry = reference_join
    _, distractor_geometry = distractor_join
    tree = cKDTree(outline)
    distractor_off_outline, distractor_distance = _off_outline(distractor, tree)
    if not distractor_off_outline:
        return None, {**audit, "status": "original_distractor_too_close_to_outline"}

    alternatives = []
    counts = dict(distinct_at_matching_distance=0, off_outline=0, matched_to_original_join=0, eligible=0)
    for chain in visible_chains(image):
        tip = chain[0]
        if min(np.linalg.norm(tip - reference[0]), np.linalg.norm(tip - distractor[0])) < 4:
            continue
        if abs(np.linalg.norm(tip - anchor[0]) - reference_geometry[0]) > 5:
            continue
        counts["distinct_at_matching_distance"] += 1
        away, silhouette_distance = _off_outline(chain, tree)
        if not away:
            continue
        counts["off_outline"] += 1
        replacement_join = bridge(anchor, chain)
        if replacement_join is None or not similar_options(reference_geometry, replacement_join[1]):
            continue
        counts["matched_to_original_join"] += 1
        _, geometry = replacement_join
        if not similar_options(distractor_geometry, geometry):
            continue
        counts["eligible"] += 1
        difference = np.linalg.norm((geometry - reference_geometry) / [5, 25, 25])
        alternatives.append((difference, chain, geometry, silhouette_distance))

    audit.update(search_counts=counts, reference_geometry=reference_geometry.tolist(),
                 distractor_geometry=distractor_geometry.tolist(), distractor_silhouette_distance_px=distractor_distance)
    if not alternatives:
        reason = "retained_distractor_geometry" if counts["matched_to_original_join"] else "original_join_geometry"
        return None, {**audit, "status": "no_matched_replacement", "reason": reason}
    difference, chain, geometry, distance = min(alternatives, key=lambda item: (item[0], tuple(item[1].flat)))
    control = {**trial, "id": control_id, replaced: chain.tolist()}
    audit.update(status="matched", replacement_tip=chain[0].tolist(), replacement_geometry=geometry.tolist(),
                 replacement_silhouette_distance_px=distance, matching_distance=float(difference))
    return control, audit


def evaluate(rows, threshold):
    """Count a tie with open as an open choice. None forces a join."""
    counts = dict(original_runs=0, passing_joins=0, failed_joins=0, original_open=0,
                  control_runs=0, false_joins=0, correct_open=0)
    for row in rows:
        draws = threshold is None or row["score"] > threshold
        if row["condition"] == ORIGINAL:
            counts["original_runs"] += 1
            if draws:
                counts["passing_joins" if row["winner_passes"] else "failed_joins"] += 1
            else:
                counts["original_open"] += 1
        else:
            counts["control_runs"] += 1
            counts["false_joins" if draws else "correct_open"] += 1
    return counts


def fit_threshold(rows):
    """Weight passing originals and correctly rejected controls equally."""
    original_count = sum(row["condition"] == ORIGINAL for row in rows)
    control_count = len(rows) - original_count
    if not original_count or not control_count:
        raise ValueError("Fitting requires both original and no-valid-tip menus")
    scores = sorted({row["score"] for row in rows})
    thresholds = [float(np.nextafter(scores[0], -np.inf))]
    thresholds.extend((a + b) / 2 for a, b in zip(scores, scores[1:]))
    thresholds.append(scores[-1])

    def objective(threshold):
        counts = evaluate(rows, threshold)
        passes, opens = counts["passing_joins"], counts["correct_open"]
        # Multiplying by the opposite group size compares the rates exactly.
        return (passes * control_count + opens * original_count,
                passes, -counts["failed_joins"], -threshold)

    return max(thresholds, key=objective)


def assess(rows):
    """Compare fixed rules and a threshold refitted without each test animal."""
    animals = sorted({row["animal"] for row in rows})
    assignments = {}
    folds = []
    for animal in animals:
        train = [row for row in rows if row["animal"] != animal]
        test = [row for row in rows if row["animal"] == animal]
        threshold = fit_threshold(train)
        assignments[animal] = threshold
        folds.append(dict(animal=animal, threshold=threshold, **evaluate(test, threshold)))

    held_out = {key: sum(fold[key] for fold in folds) for key in evaluate([], None)}
    pairs = {(row["source_id"], row["scorer"]): row for row in rows if row["condition"] == CONTROL}
    originals = [row for row in rows if row["condition"] == ORIGINAL]
    separable = held_out_pairs = 0
    for original in originals:
        control = pairs[original["source_id"], original["scorer"]]
        if original["winner_passes"]:
            separable += original["score"] > control["score"]
            held_out_pairs += control["score"] <= assignments[original["animal"]] < original["score"]

    fitted = fit_threshold(rows)
    always_open = max(row["score"] for row in rows)
    return dict(
        force_join=evaluate(rows, None),
        always_open=evaluate(rows, always_open),
        pilot=dict(threshold=PILOT_THRESHOLD, **evaluate(rows, PILOT_THRESHOLD)),
        fit_all=dict(threshold=fitted, **evaluate(rows, fitted)),
        held_out=held_out,
        folds=folds,
        original_menus_without_passing_shape=sorted({
            row["source_id"] for row in originals if not row["passing_candidate_available"]
        }),
        pair_runs=len(originals),
        pairs_that_any_single_threshold_could_get_right=separable,
        pairs_both_right_held_out=held_out_pairs,
    )


def score_rows(trial, key, record):
    """Apply the penalty on the final ranking-score scale, then grade the winners."""
    anchor = np.asarray(trial["anchor"][0])
    gaps = {tip: float(np.linalg.norm(anchor - trial[tip][0])) for tip in "AB"}
    candidates = record["candidates"]
    penalized = [
        {**candidate, "scores": [score - DISTANCE_PENALTY * gaps[candidate["destination"]]
                                 for score in candidate["scores"]]}
        for candidate in candidates
    ]
    winners = candidate_winners(penalized)["joint"]
    passing = {
        i for i, candidate in enumerate(candidates)
        if candidate["destination"] == key["correct"]
        and grade_path(np.asarray(candidate["path"]), key["arc"])[1]
    }
    for j, (scorer, indices) in enumerate(zip(SCORERS, winners, strict=True)):
        choices = [penalized[i] for i in indices]
        yield dict(
            id=trial["id"], source_id=key["source_id"], animal=key["animal"],
            condition=key["condition"], scorer=scorer,
            score=max(candidate["scores"][j] for candidate in choices),
            winner_passes=all(i in passing for i in indices),
            passing_candidate_available=bool(passing),
            winning_tips="|".join(sorted({candidate["destination"] for candidate in choices})),
            winning_shapes="|".join(sorted({candidate["shape"] for candidate in choices})),
        )


def run(source, predictions, output):
    trials = read_jsonl(source / "trials.jsonl")
    keys = {key["id"]: key for key in read_jsonl(source / "answers.jsonl")}
    originals = {row["id"]: row for row in read_jsonl(predictions) if row["mode"] == "integrated"}
    if {trial["id"] for trial in trials} != keys.keys() or keys.keys() != originals.keys():
        raise ValueError("Natural trial, key, and integrated prediction IDs must agree")
    outlines = {animal: source_outline(animal) for animal in sorted({key["animal"] for key in keys.values()})}
    model = ArcComparison()
    included, included_keys, audit, rows = [], [], [], []
    with np.load(source / "images.npz") as images, ThreadPoolExecutor(max_workers=4) as pool:
        jobs = []
        for trial in trials:
            source_id = trial["id"]
            key = keys[source_id]
            image = images[source_id]
            control, match = matched_open_trial(trial, key, image, outlines[key["animal"]])
            audit.append(match)
            if control is None:
                continue
            original_key = {**key, "source_id": source_id, "condition": ORIGINAL}
            control_key = dict(id=control["id"], source_id=source_id, animal=key["animal"],
                               condition=CONTROL, correct=None)
            included.extend((trial, control))
            included_keys.extend((original_key, control_key))
            rows.extend(score_rows(trial, original_key, originals[source_id]))
            jobs.append((control, control_key, pool.submit(predict_trial, control, image, model)))
        for control, key, job in jobs:
            records, _ = job.result()
            integrated = next(row for row in records if row["mode"] == "integrated")
            rows.extend(score_rows(control, key, integrated))

    direct = [row for row in rows if row["scorer"] == "direct"]
    vsa = [row for row in rows if row["scorer"] != "direct"]
    results = dict(direct=assess(direct), vsa=assess(vsa))
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "trials.jsonl", included)
    write_jsonl(output / "answers.jsonl", included_keys)
    save_json(output / "matching.json", audit)
    write_csv(output / "graded_scores.csv", rows)
    save_json(output / "summary.json", dict(
        source_trials=len(trials), matched_pairs=len(included) // 2,
        distance_penalty=DISTANCE_PENALTY, results=results,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/step6_plain_natural")
    parser.add_argument("--predictions", type=Path, default=ROOT / "outputs/continuous_arc/predictions.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/leave_open")
    args = parser.parse_args()
    run(args.source, args.predictions, args.output)
