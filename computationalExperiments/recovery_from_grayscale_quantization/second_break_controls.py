"""Paired closure controls with a movable, detached stroke on the outer route."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .edge_chain_choices import bridge, read_jsonl, similar_options, visible_runs, write_jsonl
from .make_outline_benchmark import ROOT, write_csv
from .matched_chain_scores import MatchedScores, SCORERS, choose, predict_from_runs
from .score_local_curves import read_rows


CENTER = np.array([64, 64])
SEPARATIONS = (2, 4, 6, 8)


def rotate(points, turns):
    xy = np.asarray(points, dtype=np.int32) - CENTER
    for _ in range(turns):
        xy = np.column_stack((-xy[:, 1], xy[:, 0]))
    return (xy + CENTER).astype(np.int32)


def make_pair(radius, offset, turns, gap, swap, remote_offset=7):
    """The hidden outline joins one of the two branches through the distant stroke."""
    arms = [
        [(61,64), (32,64), (20,52), (20,33), (34,18), (56,18)],
        [(66,64-offset), (96,64-offset), (104,50), (104,36), (93,18+remote_offset), (80,18+remote_offset)],
        [(66,64+offset), (108,64+offset), (120,60), (120,30), (103,18-remote_offset), (80,18-remote_offset)],
    ]
    base = np.full((129,129), 192, np.uint8)
    for arm in arms:
        cv2.polylines(base, [rotate(arm, turns)], False, 64, 1)
    # Match the aperture rim removed by the original benchmark.
    side_x = int(np.sqrt((radius+1.5)**2 - offset**2)) + 1
    marks = rotate([(64-radius-2,64), (64+side_x,64-offset), (64+side_x,64+offset)], turns)
    if swap:
        marks[[1,2]] = marks[[2,1]]
    public = dict(center=CENTER.tolist(), radius=radius, tips=marks.tolist())
    cv2.circle(base, tuple(CENTER), radius, 128, -1)
    spacing = 2*remote_offset
    pair = f"r{radius}_offset{offset}_rot{turns}_gap{gap}_spacing{spacing}"
    result = []
    for branch in (1,2):
        y = arms[branch][-1][1]
        middle = [(56+gap,18), (80-gap,y)]
        reference = rotate(arms[0] + middle + arms[branch][::-1] + [arms[0][0]], turns)
        correct = "AB"[(branch-1) ^ int(swap)]
        truth = dict(pair=pair, separation=gap, tip_spacing=spacing, correct=correct, reference=reference.tolist(),
                     middle=rotate(middle, turns).tolist())
        image = base.copy()
        cv2.polylines(image, [rotate(middle, turns)], False, 64, 1)
        result.append((public, dict(truth, condition="present"), image))
        result.append((public, dict(truth, condition="erased"), base.copy()))
    return result


def generate(output):
    rng = np.random.default_rng(471)
    records = []
    for radius, offset in ((12,4), (18,7)):
        for turns in range(4):
            swap = rng.integers(2)
            for gap in SEPARATIONS:
                records.extend(make_pair(radius, offset, turns, gap, swap))
            for gap in (2,4):
                records.extend(make_pair(radius, offset, turns, gap, swap, remote_offset=2))
    trials, answers, images = [], [], {}
    for n, i in enumerate(rng.permutation(len(records)), 1):
        trial, truth, image = records[i]
        key = f"trial_{n:03d}"
        trials.append(dict(id=key, **trial))
        answers.append(dict(id=key, **truth))
        images[key] = image
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output/"trials.jsonl", trials)
    np.savez_compressed(output/"images.npz", **images)
    write_jsonl(output/"answers.jsonl", answers)


def thin_stroke_runs(image, center, radius):
    """Recover the two physical tips of each isolated one-pixel stroke in these controls."""
    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
    ink = ((image < 128) & ((x-center[0])**2 + (y-center[1])**2 > (radius+1.5)**2)).astype(np.uint8)
    ink[:2] = ink[-2:] = 0
    ink[:,:2] = ink[:,-2:] = 0
    kernel = np.ones((3,3), np.uint8)
    kernel[1,1] = 0
    neighbors = cv2.filter2D(ink, cv2.CV_16S, kernel, borderType=cv2.BORDER_CONSTANT)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    runs = []
    for contour in contours:
        xy = contour[:,0,:]
        tips = np.flatnonzero(neighbors[xy[:,1],xy[:,0]] == 1)
        if len(tips) == 2:
            chain = xy[tips[0]:tips[1]+1]
            if len(chain) >= 6:
                runs.append(chain)
    return runs


def marked_trial(public, runs):
    oriented = sorted([p for run in runs for p in (run,run[::-1])], key=lambda p: tuple(p[:6].ravel()))
    chains = []
    for tip in public["tips"]:
        matches = [p for p in oriented if np.array_equal(p[0], tip)]
        if not matches:
            raise ValueError(f"No visible chain at marked tip {tip}")
        chains.append(matches[0])
    a, b = [bridge(chains[0], c) for c in chains[1:]]
    if not similar_options(a[1], b[1]):
        raise ValueError("The two local joins do not meet the benchmark's matching rule")
    return dict(public, **dict(zip(("anchor","A","B"), chains)))


def predict_public(source, output):
    """Only anonymous marked tips and the displayed raster enter prediction."""
    trials = read_jsonl(source/"trials.jsonl")
    scores = MatchedScores()
    rows = []
    with np.load(source/"images.npz") as images:
        ids = {t["id"] for t in trials}
        if ids != set(images.files) or len(ids) != len(trials):
            raise ValueError("Each public trial must have exactly one image")
        for public in trials:
            image = images[public["id"]]
            for name, extractor in (("region_border",visible_runs), ("stroke_tips",thin_stroke_runs)):
                runs = extractor(image, public["center"], public["radius"])
                trial = marked_trial(public, runs)
                for r in predict_from_runs(trial, image.shape, runs, scores):
                    if r["order"] == "ordered":
                        rows.append(dict(extractor=name, runs=len(runs), **r))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"predictions.csv", rows)


def summarize(rows, keys):
    truth = {k["id"]: k for k in keys}
    ids = {(r["id"],r["extractor"],r["scorer"]) for r in rows}
    expected = {(k["id"],e,s) for k in keys for e in ("region_border","stroke_tips") for s in SCORERS}
    if ids != expected or len(ids) != len(rows) or len(truth) != len(keys):
        raise ValueError("Incomplete or duplicated prediction or answer IDs")
    groups = defaultdict(list)
    for r in rows:
        k = truth[r["id"]]
        for sep in (k["separation"], "all"):
            groups[r["extractor"],r["scorer"],k["condition"],k["tip_spacing"],sep].append((r,k))
    results = []
    for (extractor,scorer,condition,spacing,sep), group in groups.items():
        pairs = defaultdict(list)
        correct = ties = direct_routes = relay_trials = both_eligible = 0
        for r,k in group:
            pairs[k["pair"]].append((r,k))
            correct += r["choice"] == k["correct"]
            ties += r["choice"] == "tie"
            direct_routes += any(int(r["direct_routes_"+c]) for c in "AB")
            relay_trials += any(int(r["relay_routes_"+c]) for c in "AB")
            both_eligible += all(int(r["relay_routes_"+c]) for c in "AB")
        both = flips = local_flips = route_only_both = 0
        for pair in pairs.values():
            if len(pair) != 2 or {k["correct"] for _,k in pair} != {"A","B"}:
                raise ValueError("Expected two worlds with opposite answers")
            both += all(r["choice"] == k["correct"] for r,k in pair)
            flips += {r["choice"] for r,_ in pair} == {"A","B"}
            local_flips += {r["local_choice"] for r,_ in pair} == {"A","B"}
            route_only_both += all(choose(float(r["route_A"]),float(r["route_B"])) == k["correct"]
                                   for r,k in pair)
        results.append(dict(extractor=extractor, scorer=scorer, condition=condition, tip_spacing=spacing, separation=sep,
                            pairs=len(pairs), both_correct=both, switches=flips, local_switches=local_flips,
                            route_only_both_correct=route_only_both,
                            trials=len(group), correct=correct, ties=ties, credit=correct+.5*ties,
                            trials_with_single_return=direct_routes, trials_with_extra_fragment=relay_trials,
                            trials_with_both_routes=both_eligible))
    return results


def audit_pairs(trials, keys, images):
    """Validate the intervention and its pixel and chain controls independently of the choices."""
    public = {t["id"]: t for t in trials}
    pairs = defaultdict(dict)
    for k in keys:
        pairs[k["pair"]][k["condition"],k["correct"]] = k
    audits = []
    for name, group in pairs.items():
        if set(group) != {(cond,c) for cond in ("present","erased") for c in "AB"}:
            raise ValueError("Each pair needs both source contours and both erased copies")
        ka, kb = [group["present",c] for c in "AB"]
        ta, tb = public[ka["id"]], public[kb["id"]]
        ia, ib = images[ka["id"]], images[kb["id"]]
        ea, eb = [images[group["erased",c]["id"]] for c in "AB"]
        y, x = np.ogrid[:ia.shape[0],:ia.shape[1]]
        cx,cy = ta["center"]
        changed = ia != ib
        distances = np.sqrt((x-cx)**2+(y-cy)**2)
        if not changed.any() or changed[distances<=29].any() or not np.array_equal(ea,eb):
            raise ValueError("Failed pixel counterfactual")
        for k in group.values():
            if any(public[k["id"]][f] != ta[f] for f in ("tips","radius","center")):
                raise ValueError("Local marks changed")
        for t,k,im in ((ta,ka,ia),(tb,kb,ib)):
            # Reconstituting the source loop must cover the full marked correct stub
            # and pass through both ends of the dark, detached stroke.
            loop = np.zeros_like(im)
            cv2.polylines(loop, [np.asarray(k["reference"],np.int32)], True, 1, 1)
            tip_hits = [loop[py,px] for px,py in t["tips"]]
            if tip_hits != [1,int(k["correct"]=="A"),int(k["correct"]=="B")]:
                raise ValueError("Marked destination disagrees with constructed outline")
            fragment = np.zeros_like(im)
            cv2.polylines(fragment,[np.asarray(k["middle"],np.int32)],False,1,1)
            if not np.array_equal(im!=ea,fragment.astype(bool)) or not loop[fragment.astype(bool)].all():
                raise ValueError("Erasure must remove exactly the visible fragment of the source loop")
        remote = []
        for extractor in (visible_runs, thin_stroke_runs):
            marked = [marked_trial(t, extractor(im,t["center"],t["radius"])) for t,im in ((ta,ia),(tb,ib))]
            if not all(np.array_equal(marked[0][c], marked[1][c]) for c in ("anchor","A","B")):
                raise ValueError("A supplied chain changed between worlds")
            runs = extractor(ia, ta["center"], ta["radius"])
            endpoints = np.array(ka["middle"])
            remote.append(sum(np.array_equal(p[[0,-1]], endpoints) or np.array_equal(p[[-1,0]], endpoints)
                              for p in runs))
            if extractor == thin_stroke_runs:
                for m,k in zip(marked,(ka,kb)):
                    ends = np.array(k["middle"])
                    physical = np.stack((m["anchor"][-1], m[k["correct"]][-1]))
                    if not np.allclose(np.linalg.norm(ends-physical, axis=1), k["separation"]):
                        raise ValueError("Recovered break distances disagree with the constructed scene")
        audits.append(dict(pair=name, separation=ka["separation"], tip_spacing=ka["tip_spacing"],
                           differing_pixels=int(changed.sum()),
                           nearest_changed_pixel=float(distances[changed].min()), erased_images_identical=True,
                           marked_chains_identical=True, border_extracted_fragment=remote[0],
                           stroke_extracted_fragment=remote[1]))
    return audits


def plot_example(source, keys, output):
    pair = "r12_offset4_rot0_gap4_spacing14"
    trials = {r["id"]:r for r in read_jsonl(source/"trials.jsonl")}
    krows = [next(k for k in keys if k["pair"]==pair and k["condition"]==cond and k["correct"]==choice)
             for cond,choice in (("present","A"),("present","B"),("erased","A"))]
    fig, axes = plt.subplots(2,3,figsize=(9.4,5.6),height_ratios=(2.3,1),layout="constrained")
    with np.load(source/"images.npz") as images:
        for i,k in enumerate(krows):
            t, im = trials[k["id"]], images[k["id"]]
            ax, zoom = axes[:,i]
            for panel in (ax,zoom):
                panel.imshow(im,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
                panel.set(xticks=[],yticks=[])
            for label,color,tip in zip(("Start","A","B"),("#197066","#bf5700","#674ac2"),t["tips"]):
                ax.scatter(*tip,color=color,s=19)
                ax.annotate(label, tip, xytext=(-19,6) if label=="Start" else (3,5 if tip[1]<64 else -10),
                            textcoords="offset points",color=color,fontsize=9,weight="bold")
            ax.add_patch(plt.Rectangle((51,7),34,23,fill=False,ec="#4b6584",lw=1.2))
            zoom.set(xlim=(50,86),ylim=(30,6))
            ax.set_title(("Outline continues to "+k["correct"]) if i<2 else "Distant fragment erased")
    axes[0,0].set_ylabel("Whole scene")
    axes[1,0].set_ylabel("Distant break")
    fig.savefig(output/"examples.png",dpi=155)
    plt.close(fig)


def grade(source, output):
    keys = read_jsonl(source/"answers.jsonl")
    with np.load(source/"images.npz") as images:
        audits = audit_pairs(read_jsonl(source/"trials.jsonl"), keys, images)
    write_csv(output/"pair_checks.csv", audits)
    write_csv(output/"summary.csv", summarize(read_rows(output/"predictions.csv"), keys))
    plot_example(source, keys, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/second_break_controls")
    parser.add_argument("--replay",type=Path,help="Predict using only this directory's trials.jsonl and images.npz")
    args = parser.parse_args()
    if args.replay:
        predict_public(args.replay,args.output)
    else:
        generate(args.output)
        predict_public(args.output,args.output)
        grade(args.output,args.output)
