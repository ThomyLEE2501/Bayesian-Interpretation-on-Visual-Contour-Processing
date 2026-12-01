"""Paired, equal-ink pelican bill completions under controlled background phases."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from computationalExperiments.recovery_from_grayscale_quantization.grayscale_fields import composite
from computationalExperiments.recovery_from_grayscale_quantization.make_animal_face_stimuli import (
    DEMO, PATTERNS, display_bins,
)


def draw_pair(observed, alpha, y0, height=18):
    """Mask used only by the stimulus maker. x(y) traces the exposed upper bill rim."""
    y1 = y0 + height
    rim = np.array([np.flatnonzero(row >= 128)[-1] if np.any(row >= 128) else -1
                    for row in alpha])
    ink = cv2.Canny(observed, 30, 80) > 0
    # A horizontal slice through a visible stripe outside the bird. Choose the
    # endpoint with closest stroke length, without inspecting any encoder score.
    targets = np.flatnonzero(ink[y0] & ink[y0-1] & (alpha[y0] == 0))
    targets = [x for x in targets if x >= rim[y0]+5 and abs(x-rim[y1]) <= height]
    if not targets:
        return None
    foil = min(targets, key=lambda x: abs(abs(x-rim[y1])-abs(rim[y0]-rim[y1])))
    ys = np.arange(y0, y1+1)
    true_x = rim[ys]
    false_x = np.rint(np.linspace(foil, rim[y1], len(ys))).astype(int)
    # Two short true flanks give both alternatives the same visible bill fragments.
    for row in (*range(y0-4,y0+1), *range(y1,y1+5)):
        ink[row, rim[row]] = True
    left = min(true_x.min(), false_x.min())-1
    right = max(true_x.max(), false_x.max())+2
    ink[y0+1:y1, left:right] = False
    base = np.where(ink, 0, 255).astype("uint8")
    good, bad = base.copy(), base.copy()
    good[ys,true_x] = 0
    bad[ys,false_x] = 0
    assert np.count_nonzero(good != base) == np.count_nonzero(bad != base) == height-1
    assert not np.array_equal(good,bad)
    return base, good, bad, int(foil), int(rim[y0])


def continuation_groups(chains):
    """Iteratively join endpoint pairs that face each other across a short gap."""
    chains = list(chains)
    while chains:
        ends = [end for line in chains for end in (line, line[::-1])]
        points = np.array([line[0] for line in ends], dtype=float)
        tangents = np.array([line[0]-line[4] for line in ends], dtype=float)
        tangents /= np.maximum(np.linalg.norm(tangents,axis=1,keepdims=True), 1e-8)
        candidates = []
        for i,j in sorted(cKDTree(points).query_pairs(6.)):
            if i//2 == j//2:
                continue
            gap = points[j]-points[i]
            length = np.linalg.norm(gap)
            if length < 1:
                continue
            direction = gap/length
            alignment = min(tangents[i]@direction, -tangents[j]@direction)
            if alignment > np.cos(np.pi/4):
                candidates.append((length+4*(1-alignment),i,j))
        if not candidates:
            break
        _,i,j = min(candidates)
        a,b = ends[i][::-1], ends[j]
        count = int(np.max(np.abs(a[-1]-b[0])))+1
        bridge = np.rint(np.linspace(a[-1],b[0],count)).astype(int)[1:-1]
        chains = [line for k,line in enumerate(chains) if k not in (i//2,j//2)]
        chains.append(np.concatenate((a,bridge,b)))
    return chains


def chain_embedding(chains, spans):
    # Vote for the position and orientation of two points on the SAME traced
    # chain, at a fixed separation in tracing steps. Reversing a chain is immaterial.
    hist = np.zeros((len(spans),16,16,8))
    for k,span in enumerate(spans):
        for line in chains:
            a,b = line[:-span],line[span:]
            if not len(a):
                continue
            delta = b-a
            x,y = ((a+b)//16).T
            angle = np.arctan2(delta[:,1],delta[:,0]) % np.pi
            orientation = np.floor(angle*8/np.pi).astype(int)%8
            np.add.at(hist[k],(y,x,orientation),1)
    smooth = gaussian_filter(hist,(0,.65,.65,.65),mode=("nearest","nearest","nearest","wrap"))
    return np.sqrt(smooth).ravel()


def unit(values):
    v = values.astype(np.float64).ravel()
    return v/max(np.linalg.norm(v),1e-12)


def embeddings(image, net, detector):
    # Use the complete frame for both encoders. Caffe ImageNet channel means in BGR order.
    blob = cv2.dnn.blobFromImage(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR),size=(227,227),
                                mean=(104.,117.,123.))
    net.setInput(blob)
    cnn = np.concatenate([unit(f) for f in net.forward(["fire3/concat","fire5/concat","fire9/concat"])])
    detector.detectEdges(image)
    segments = [s.reshape(-1,2).astype(int) for s in detector.getSegments() if len(s)>=6]
    spans = (4,12,24)
    return {"pixels": unit(image.astype(float)-image.mean()), "cnn": unit(cnn),
            "local_edges": unit(chain_embedding(segments,(4,))),
            "traced_chains": unit(chain_embedding(segments,spans)),
            "grouped_chains": unit(chain_embedding(continuation_groups(segments),spans))}


def run(weights, output):
    output.mkdir(parents=True,exist_ok=True)
    net = cv2.dnn.readNetFromCaffe(str(weights/"deploy.prototxt"), str(weights/"squeezenet_v1.1.caffemodel"))
    detector = cv2.ximgproc.createEdgeDrawing()
    face,alpha = np.array(Image.open(DEMO/"face_128.png")).transpose(2,0,1)
    grid = (np.arange(128)+.5)/128
    x,y = np.meshgrid(grid,grid)
    rows, examples = [], []
    for phase in np.arange(16)/16:
        field = replace(PATTERNS[2],phase=phase).values(x,y,160)
        ref = np.rint(composite(field, face, alpha/255.)).astype("uint8")
        observed = display_bins(ref,128,0)
        truth = embeddings(ref,net,detector)
        for row in (54,62,70,78):
            pair = draw_pair(observed,alpha,row)
            record = dict(phase=phase,row=row,eligible=pair is not None)
            rows.append(record)
            if pair is None:
                continue
            base,good,bad,foil_x,bill_x = pair
            record.update(foil_x=foil_x,bill_x=bill_x,added_pixels=int(np.sum(base!=good)))
            correct,foil = embeddings(good,net,detector),embeddings(bad,net,detector)
            for name,v in truth.items():
                record[name] = float(v@(correct[name]-foil[name]))
            if len(examples)<2 and (not examples or phase==.25):
                examples.append((phase,ref,observed,base,good,bad))
    valid = [r for r in rows if r["eligible"]]
    if not valid:
        raise ValueError("No stripe endpoint met the stimulus criteria.")
    with (output/"rankings.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=valid[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for name in truth:
        margins=np.array([r[name] for r in valid])
        print(f"{name}: {sum(margins>1e-10)} wins, {sum(abs(margins)<=1e-10)} ties / {len(valid)}, median {np.median(margins):.6f}")
    print(f"{len(valid)} eligible pairs from {len(rows)} attempts, {len(set(r['phase'] for r in valid))} stripe phases")
    fig,axes=plt.subplots(len(examples),5,figsize=(10,2.2*len(examples)),squeeze=False,layout="constrained")
    for axs,(phase,*panels) in zip(axes,examples):
        for ax,panel,title in zip(axs,panels,("Gray reference","Two-tone input","Shared fragments","Bill to bill","Bill to stripe")):
            ax.imshow(panel,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.set(title=title,xticks=[],yticks=[])
        axs[0].set_ylabel(f"Phase {phase:g}")
    fig.savefig(output/"pairs.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=Path(".venv/pelican_cnn"))
    parser.add_argument("--output",type=Path,default=Path("outputs/pelican_contour_grouping"))
    args=parser.parse_args()
    run(args.weights,args.output)
