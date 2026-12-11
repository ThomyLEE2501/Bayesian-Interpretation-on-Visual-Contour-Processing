"""Small, exactly enumerable observations for checking the future resonator."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from contour_models.contour_resonator import top
from .edge_chain_choices import read_jsonl
from .make_outline_benchmark import write_csv
from .matched_chain_scores import SEEDS
from .score_local_curves import read_rows


NAMES = [tip + "/" + bend for tip in "AB"
         for bend in ("cubic","straight","bow_-0.1","bow_+0.1","bow_-0.2","bow_+0.2")]


def dictionary(seed, dim=512):
    """Unit-length products of independent random +/-1 destination and shape vectors."""
    rng = np.random.default_rng([seed, 7851])
    destinations = rng.choice([-1,1], size=(2,dim))
    shapes = rng.choice([-1,1], size=(6,dim))
    products = (destinations[:,None,:] * shapes[None,:,:]).reshape(12,dim) / np.sqrt(dim)
    return destinations, shapes, products


def known_factors(output):
    rows = []
    for seed in SEEDS:
        _, _, codes = dictionary(seed)
        single = mixture = 0
        for i in range(len(codes)):
            single += top(codes @ codes[i]) == (i,)
        for i,j in combinations(range(len(codes)),2):
            mixture += top(codes @ (codes[i]+codes[j])) == (i,j)
        rows.append(dict(seed=seed, dim=codes.shape[1], known_products=len(codes), recovered=single,
                         equal_mixtures=66, both_tied_at_top=mixture))
    write_csv(output/"known_factors.csv", rows)
    return rows


def pack_scores(scores, codes):
    """Return a simple weighted sum and one compensated for dictionary overlap."""
    centered = scores - scores.mean(axis=1, keepdims=True)
    gram = codes @ codes.T
    coefficients = np.linalg.solve(gram,centered.T).T
    return centered, centered @ codes, coefficients @ codes


def load_public_scores(output):
    trials = defaultdict(dict)
    for r in read_rows(output/"shape_scores.csv"):
        name = r["destination"] + "/" + r["shape"]
        if name in trials[r["id"]]:
            raise ValueError("Duplicate candidate in public scores")
        trials[r["id"]][name] = r
    ids = sorted(trials)
    if any(set(candidates) != set(NAMES) for candidates in trials.values()):
        raise ValueError("Each public menu must contain the same twelve labeled candidates")
    scores = {seed: np.array([[float(trials[i][n][f"vsa_{seed}"]) for n in NAMES] for i in ids])
              for seed in SEEDS}
    return ids, scores


def transfer_public_scores(output):
    ids, scores_by_seed = load_public_scores(output)
    results = []
    for seed, scores in scores_by_seed.items():
        destinations, shapes, codes = dictionary(seed)
        centered, plain, calibrated = pack_scores(scores, codes)
        if seed == 0:
            np.savez_compressed(output/"step5_observations_seed0.npz", ids=ids, names=NAMES,
                                destinations=destinations, shapes=shapes, observations=calibrated)
        for method, vectors in (("weighted_sum",plain), ("overlap_corrected",calibrated)):
            recovered = vectors @ codes.T
            for i, trial_id in enumerate(ids):
                original, readout = top(scores[i]), top(recovered[i])
                results.append(dict(id=trial_id, seed=seed, method=method,
                                    score_winners="|".join(NAMES[j] for j in original),
                                    vector_winners="|".join(NAMES[j] for j in readout),
                                    identical=int(original==readout),
                                    max_score_error=np.abs(recovered[i]-centered[i]).max()))
    write_csv(output/"score_transfer.csv", results)


def summarize_transfer(output, keys_file):
    keys = {r["id"]:r for r in read_jsonl(keys_file)}
    groups = defaultdict(list)
    for r in read_rows(output/"score_transfer.csv"):
        group = "portraits" if "arc" in keys[r["id"]] else "controls"
        groups[group,int(r["seed"]),r["method"]].append(r)
    rows = [dict(group=g,seed=s,method=m,trials=len(v),same_winners=sum(int(r["identical"]) for r in v),
                 max_score_error=max(float(r["max_score_error"]) for r in v))
            for (g,s,m),v in sorted(groups.items())]
    write_csv(output/"score_transfer_summary.csv",rows)
    return rows
