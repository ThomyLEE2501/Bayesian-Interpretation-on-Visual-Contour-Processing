"""Compare direct and shared-start completions to the actual distal bill tip."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .run_pelican_pilot import DEMO, PATTERNS, composite, display_bins, embeddings


def late_branch(rim, target, prefix):
    """Retain the rim through prefix; smoothly steer outward in subsequent rows."""
    path = rim.copy()
    remaining = len(path) - prefix
    if abs(target - rim[prefix-1]) > remaining:
        return None
    for i in range(prefix, len(path)):
        t = (i-prefix+1)/remaining
        desired = rim[i] + (target-rim[-1])*t*t*(3-2*t)
        # One pixel per row, with 8-connectivity and a reachable endpoint.
        left = max(path[i-1]-1, target-(len(path)-1-i), rim[i])
        right = min(path[i-1]+1, target+(len(path)-1-i))
        if left > right:
            return None
        path[i] = np.clip(np.rint(desired), left, right)
    return path


def candidates(edges, alpha, start):
    # In the right half of this annotated portrait the lowest occupied row is
    # the bill tip. The upper (right-hand) rim approaches it from the head.
    bill = alpha[:,64:] >= 128
    tip = np.flatnonzero(bill.any(axis=1))[-1]
    ys = np.arange(start, tip+1)
    rim = np.array([64+np.flatnonzero(row)[-1] for row in bill[start:tip+1]])
    # The wrong endpoint must continue into an observed exterior stripe.
    possible = np.flatnonzero(edges[tip] & (alpha[tip] == 0))
    for target in possible:
        if not rim[-1]+5 <= target <= alpha.shape[1]-3:
            continue
        if not edges[tip+1, target-1:target+2].any():
            continue
        shared = late_branch(rim, target, prefix=13)
        if shared is None:
            continue
        direct = np.rint(np.linspace(rim[0], target, len(ys))).astype(int)
        if max(abs(np.diff(direct))) > 1:
            continue
        # Clear the same narrow corridors for both conditions so the reference,
        # base drawing, correct drawing, start and two destinations are identical.
        corridor = np.zeros(alpha.shape, dtype=np.uint8)
        for path in (rim, direct, shared):
            corridor[ys,path] = 1
        clear = cv2.dilate(corridor, np.ones((3,3), np.uint8)).astype(bool)
        base = np.where(edges,0,255).astype(np.uint8)
        base[start+1:tip][clear[start+1:tip]] = 255
        for row in range(start-4,start+1):
            base[row,64+np.flatnonzero(bill[row])[-1]] = 0
        # Preserve a short lower-rim fragment at the distal tip in every drawing.
        for row in range(tip-3,tip+1):
            base[row,64+np.flatnonzero(bill[row])[0]] = 0
        base[tip,rim[-1]] = 0
        drawings = []
        for path in (rim, direct, shared):
            drawing = base.copy()
            drawing[ys,path] = 0
            drawings.append(drawing)
        counts = [np.count_nonzero(im != base) for im in drawings]
        if len(set(counts)) != 1:
            continue
        assert np.all(np.abs(np.diff(rim)) <= 1)
        assert np.array_equal(drawings[0][:start+13], drawings[2][:start+13])
        assert shared[-1] == direct[-1] == target and rim[-1] != target
        return base, drawings, rim, direct, shared, ys, counts[0]
    return None


def illustrate(output, examples):
    fig, axes = plt.subplots(len(examples),5,figsize=(11,2.3*len(examples)),
                             squeeze=False,layout="constrained")
    for axs, (label, ref, obs, good, bad, base, ys, rim, shared) in zip(axes, examples):
        diagram = cv2.cvtColor(base,cv2.COLOR_GRAY2RGB)
        diagram[ys,rim] = (0,122,116)
        diagram[ys,shared] = (190,81,31)
        common = rim == shared
        diagram[ys[common],rim[common]] = (78,54,154)
        for ax, im, title in zip(axs,(ref,obs,good,bad,diagram),
                                 ("Grayscale reference","Two-tone input","To the bill tip",
                                  "To the stripe","Paths enlarged")):
            ax.imshow(im,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.set(xticks=[],yticks=[],title=title)
        axs[-1].set(xlim=(rim.min()-5,127),ylim=(ys[-1]+5,ys[0]-5))
        axs[0].set_ylabel(label)
    fig.supxlabel("Enlargement only: purple = shared, teal = bill, orange = stripe",fontsize=10)
    fig.savefig(output/"bill_tip_pairs.png",dpi=165)
    plt.close(fig)


def run(weights, output):
    output.mkdir(parents=True,exist_ok=True)
    net = cv2.dnn.readNetFromCaffe(str(weights/"deploy.prototxt"),
                                   str(weights/"squeezenet_v1.1.caffemodel"))
    detector = cv2.ximgproc.createEdgeDrawing()
    face, alpha = np.asarray(Image.open(DEMO/"face_128.png")).transpose(2,0,1)
    axis = (np.arange(128)+.5)/128
    x,y = np.meshgrid(axis,axis)
    rows,examples = [],[]
    incomplete_scores = []
    quantized_scores = []
    for baseline in (160,152,144):
        for phase in np.arange(16)/16:
            field = replace(PATTERNS[2],phase=phase).values(x,y,baseline)
            ref = np.rint(composite(field,face,alpha/255.)).astype(np.uint8)
            observed = display_bins(ref,128,0)
            truth = embeddings(ref,net,detector)
            two_tone = embeddings(observed,net,detector)
            edges = cv2.Canny(observed,30,80)>0
            for start in (54,62,70,78):
                pair = candidates(edges,alpha,start)
                record = dict(baseline=baseline,phase=phase,start=start,eligible=pair is not None)
                rows.append(record)
                if pair is None:
                    continue
                base, (good,early,late), rim,direct,shared,ys,ink = pair
                good_code = embeddings(good,net,detector)
                base_code = embeddings(base,net,detector)
                record.update(tip_y=ys[-1],tip_x=rim[-1],stripe_x=shared[-1],ink=ink)
                for name, drawing, path in (("direct",early,direct),("shared",late,shared)):
                    foil = embeddings(drawing,net,detector)
                    record[name+"_prefix"] = int(np.flatnonzero(rim != path)[0])
                    record[name+"_different_rows"] = int(np.count_nonzero(rim != path))
                    for metric in truth:
                        record[name+"_"+metric] = float(truth[metric] @ (good_code[metric]-foil[metric]))
                        if name == "shared":
                            reference = truth[metric]
                            incomplete = float(reference @ base_code[metric])
                            tip_score = float(reference @ good_code[metric])
                            stripe_score = float(reference @ foil[metric])
                            incomplete_scores.append(dict(baseline=baseline, phase=phase, start=start,
                                ink_added=ink, scorer=metric, incomplete=incomplete, tip=tip_score,
                                stripe=stripe_score, tip_minus_incomplete=tip_score-incomplete,
                                stripe_minus_incomplete=stripe_score-incomplete))
                            q = two_tone[metric]
                            quantized_scores.append(dict(baseline=baseline, phase=phase, start=start,
                                ink_added=ink, scorer=metric, incomplete=float(q @ base_code[metric]),
                                tip=float(q @ good_code[metric]), stripe=float(q @ foil[metric]),
                                tip_on_observed_edge=np.count_nonzero((good != base) & edges),
                                stripe_on_observed_edge=np.count_nonzero((late != base) & edges)))
                if not examples or (len(examples)==1 and baseline==144 and phase!=0):
                    examples.append((f"Baseline {baseline}\nPhase {phase:g}",ref,observed,good,late,base,ys,rim,shared))
    valid = [r for r in rows if r["eligible"]]
    with (output/"bill_tip_rankings.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=valid[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    illustrate(output,examples)
    with (output/"two_tone_reference_scores.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=quantized_scores[0].keys())
        writer.writeheader()
        writer.writerows(quantized_scores)
    with (output/"bill_tip_vs_incomplete.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=incomplete_scores[0].keys())
        writer.writeheader()
        writer.writerows(incomplete_scores)
    label, ref, _, good, bad, base, *_ = examples[0]
    fig, axes = plt.subplots(1,4,figsize=(9,2.5),layout="constrained")
    for ax, im, title in zip(axes,(ref,base,good,bad),
                             ("Grayscale reference","Incomplete drawing","Edge to tip","Edge to stripe")):
        ax.imshow(im,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
        ax.set(title=title,xticks=[],yticks=[])
    axes[0].set_ylabel(label)
    fig.savefig(output/"bill_tip_vs_incomplete.png",dpi=170)
    plt.close(fig)
    print(f"{len(valid)}/{len(rows)} eligible pairs")
    for name in ("direct","shared"):
        for metric in truth:
            margins=np.array([r[name+"_"+metric] for r in valid])
            print(name,metric,"wins",sum(margins>1e-10),"ties",sum(abs(margins)<=1e-10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=Path(".venv/pelican_cnn"))
    parser.add_argument("--output",type=Path,default=Path("outputs/pelican_contour_grouping"))
    args = parser.parse_args()
    run(args.weights,args.output)
