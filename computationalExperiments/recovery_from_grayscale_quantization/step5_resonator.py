"""Step 5. Recover destination and shape from previously encoded contour evidence."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from contour_models.contour_resonator import MAX_ROUNDS, TIE_TOLERANCE, recover, top
from .edge_chain_choices import read_jsonl, write_jsonl
from .make_outline_benchmark import ROOT, write_csv
from .matched_chain_scores import SEEDS
from .pre_step5_binding import NAMES, dictionary, load_public_scores, pack_scores


SETTINGS = {
    "step": 5,
    "seeds": list(SEEDS),
    "dimensions": 512,
    "candidates": NAMES,
    "initialization": "Equal support for every destination and every shape.",
    "round": "Multiply the observation by the mean of the current shape vectors. Compare with each destination vector by dot product divided by the square root of the dimension. Repeat for shape using the newly selected destinations.",
    "selection": "Keep every maximum within the absolute tie tolerance. Each retained vector gets equal weight. No restarts.",
    "tie_tolerance": TIE_TOLERANCE,
    "readout": "Return all combinations of the retained destinations and shapes at a stable state. Independent ties can include unsupported combinations.",
    "stop": "Compare both sets of indices after each full round. An unchanged state is stable. A previously visited nonconsecutive state is a cycle. A cycle or round limit returns no choice and stays in the denominator.",
    "max_rounds": MAX_ROUNDS,
    "observation": "Use the saved seed-zero vectors and reconstruct seeds 1 through 7 with the existing overlap correction and 12 public scores.",
}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def observations(source):
    """Read only public inputs. Check that labels and factor order agree with the saved vectors."""
    ids, tables = load_public_scores(source)
    with np.load(source/"step5_observations_seed0.npz") as data:
        destinations, shapes, _ = dictionary(0)
        if (data["ids"].tolist() != ids or data["names"].tolist() != NAMES
                or not np.array_equal(data["destinations"], destinations)
                or not np.array_equal(data["shapes"], shapes)):
            raise ValueError("Saved trial order, candidates or factor vectors do not match Step 4")
        saved = data["observations"]
    if len(ids) != 168 or saved.shape != (len(ids), SETTINGS["dimensions"]):
        raise ValueError("Expected the frozen 168 observations of 512 components")
    for seed in SEEDS:
        destinations, shapes, products = dictionary(seed)
        scores = tables[seed]
        if not np.isfinite(scores).all():
            raise ValueError("A candidate score is missing or nonfinite")
        vectors = saved if seed == 0 else pack_scores(scores, products)[2]
        yield seed, ids, vectors, destinations, shapes, products, scores


def exhaustive_choices(source, ids):
    """For verification and scoring only. Never called by the prediction stage."""
    rows = [r for r in read_jsonl(source/"shape_decisions.jsonl")
            if r["menu"] == "joint" and r["scorer"].startswith("vsa_")]
    expected = {(r["id"], int(r["scorer"].split("_")[1])): set(r["winners"]) for r in rows}
    if len(rows) != len(expected) or set(expected) != {(i, s) for i in ids for s in SEEDS}:
        raise ValueError("Missing or duplicated saved exhaustive choices")
    return expected


def verify_inputs(inputs, output):
    save_json(output/"settings.json", SETTINGS)
    source = inputs/"pre_step5"
    seed, ids, vectors, _, _, products, scores = next(observations(source))
    trials = read_jsonl(inputs/"edge_chain_choices"/"trials.jsonl")
    if sorted(t["id"] for t in trials) != ids:
        raise ValueError("The marked gaps disagree with the saved observations")
    expected = exhaustive_choices(source, ids)
    readout = vectors @ products.T
    error = float(np.max(np.abs(readout - (scores - scores.mean(axis=1, keepdims=True)))))
    if not error < 1e-10 or any({NAMES[j] for j in top(row)} != expected[i,seed]
                                for i,row in zip(ids,readout,strict=True)):
        raise ValueError("Seed-zero vectors failed the independent Step 4 readout check")
    save_json(output/"input_check.json", dict(seed=seed, trials=len(ids), candidates=len(NAMES),
              max_score_error=error, matching_winner_sets=len(ids), factor_vectors_verified=True))


def decode(vector, destinations, shapes):
    result = recover(vector, destinations, shapes)
    winners = [NAMES[d*len(shapes)+s] for d,s in result.choices]
    return dict(status=result.status, rounds=result.rounds, winners=winners,
                trace=[dict(destinations=list(state.destinations), shapes=list(state.shapes))
                       for state in result.history[1:]])


def run_controls(output):
    """Known bindings and all unordered pairs, with no portrait data."""
    totals = defaultdict(Counter)
    for size, filename in ((1,"known_products"),(2,"mixtures")):
        rows = []
        for seed in SEEDS:
            destinations, shapes, products = dictionary(seed)
            for indices in combinations(range(len(products)), size):
                vector = products[list(indices)].sum(axis=0)
                prediction = decode(vector, destinations, shapes)
                expected = top(products @ vector)
                if expected != indices:
                    raise ValueError("The supplied combination failed exhaustive decoding")
                labels = [NAMES[j] for j in expected]
                chosen = set(prediction["winners"])
                if size == 1:
                    kind = "single"
                elif labels[0].split("/")[0] == labels[1].split("/")[0]:
                    kind = "shared_destination"
                elif labels[0].split("/")[1] == labels[1].split("/")[1]:
                    kind = "shared_shape"
                else:
                    kind = "both_different"
                if not chosen:
                    outcome = prediction["status"]
                elif chosen == set(labels):
                    outcome = "exact"
                elif chosen.issubset(labels):
                    outcome = "selected_one"
                else:
                    outcome = "includes_unsupported"
                supported = int(bool(chosen.intersection(labels)))
                rows.append(dict(seed=seed, kind=kind, supplied="|".join(labels),
                                 recovered="|".join(prediction["winners"]), status=prediction["status"],
                                 rounds=prediction["rounds"], outcome=outcome, any_supported=supported))
                for group in (seed, "all"):
                    counts = totals[kind,group]
                    counts["trials"] += 1
                    counts[outcome] += 1
                    counts["any_supported"] += supported
                    counts["ties"] += int(len(chosen)>1)
        write_csv(output/(filename+".csv"), rows)
    fields = ("trials","exact","selected_one","includes_unsupported","any_supported","ties","cycle","limit")
    write_csv(output/"control_summary.csv",
              [dict(kind=k, seed=s, **{f:c[f] for f in fields}) for (k,s),c in totals.items()])


def predict(source, output):
    """Save the complete blind run without opening saved winners, animal names or answers."""
    rows = []
    for seed, ids, vectors, destinations, shapes, _, _ in observations(source):
        for trial_id, vector in zip(ids,vectors,strict=True):
            rows.append(dict(id=trial_id, seed=seed, **decode(vector,destinations,shapes)))
    write_jsonl(output/"predictions.jsonl", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT/"outputs")
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/step5_resonator")
    parser.add_argument("--stage", choices=("verify","controls","predict","grade","all"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("verify", "all"):
        verify_inputs(args.inputs, args.output)
    if args.stage in ("controls", "all"):
        run_controls(args.output)
    if args.stage in ("predict", "all"):
        predict(args.inputs/"pre_step5", args.output)
    if args.stage in ("grade", "all"):
        from .step5_evaluation import evaluate
        evaluate(args.inputs, args.output)
