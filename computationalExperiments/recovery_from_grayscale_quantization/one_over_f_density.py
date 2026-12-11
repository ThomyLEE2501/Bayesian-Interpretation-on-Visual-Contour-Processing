"""Test a 1/f spatial power density prior on two-tone development portraits."""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from .grayscale_fields import composite
from .make_animal_face_stimuli import display_bins, prepare_face
from .make_outline_benchmark import DEFAULT_OUTPUT, ROOT, SETTINGS, SOURCES, as_bytes, background, write_csv
from tools.plot_spectral_density import rings, spectrum, usable_rings
from .run_stripe_interruptions import BUDGET, choose_points, measure, predict
from .score_local_curves import read_rows


PATCH, STRIDE = 32, 8
METHODS = ("two_tone", "global", "local")


def shape_density(tile):
    """Rescale measured ring power to C/f, keeping phase and total in-band energy."""
    coeff, power = spectrum(tile)
    labels, counts, freq, band = rings(len(tile))
    active = usable_rings(power, band)
    if active.sum() < 3:
        return tile.astype(float), 0.
    f = freq[active]
    c = (counts[active] @ power[active]) / (counts[active] @ (1/f))
    gain = np.ones_like(power)
    gain[active] = np.sqrt(c / (f*power[active]))
    shaped = np.fft.ifft2(coeff * gain[labels]).real[:len(tile),:len(tile)]
    # Fit only an offset to P=C/f. A missing band also counts against a local match.
    log_ratio = 10*np.log10(np.maximum(power[band], power[active].max()*1e-12)*freq[band])
    mismatch_db = log_ratio.std()
    # A 3 dB RMS departure (about a factor of two in power) halves the adjustment.
    return shaped, float(2**(-(mismatch_db/3)**2))


def local_filter(image):
    margin = PATCH//2
    padded = np.pad(image.astype(float),margin,mode="symmetric")
    sums = np.zeros_like(padded)
    weights = np.zeros_like(padded)
    match_weights = np.zeros_like(padded)
    window = np.outer(np.hanning(PATCH+2)[1:-1], np.hanning(PATCH+2)[1:-1])
    def starts(length):
        last = length-PATCH
        return sorted(set(range(0,last+1,STRIDE)) | {last})
    for y in starts(padded.shape[0]):
        for x in starts(padded.shape[1]):
            region = np.s_[y:y+PATCH,x:x+PATCH]
            tile = padded[region]
            shaped, strength = shape_density(tile)
            sums[region] += window*strength*(shaped-tile)
            match_weights[region] += window*strength
            weights[region] += window
    crop = np.s_[margin:-margin,margin:-margin]
    return image + sums[crop]/weights[crop], match_weights[crop]/weights[crop]


def keep_observed_bins(estimate, image):
    """Choose a displayable byte that gives the original tone at the cutoff of 128."""
    return as_bytes(np.where(image < 128, np.minimum(estimate,127), np.maximum(estimate,128)))


def make_predictions(benchmark, output):
    for method in (*METHODS[1:], "local_match"):
        (output/method).mkdir(parents=True,exist_ok=True)
    predictions = {}
    for file in sorted((benchmark/"stimuli/development").glob("*.png")):
        image = np.asarray(Image.open(file).convert("L"))
        if not np.array_equal(np.unique(image),[64,192]):
            raise ValueError(f"Unexpected quantization in {file}")
        global_estimate, _ = shape_density(image)
        local_estimate, match = local_filter(image)
        Image.fromarray(as_bytes(255*match)).save(output/"local_match"/file.name)
        estimates = dict(two_tone=image, global_estimate=global_estimate,
                         local=keep_observed_bins(local_estimate,image))
        estimates["global"] = keep_observed_bins(global_estimate,image)
        for method in METHODS[1:]:
            result = estimates[method]
            if not np.array_equal(display_bins(result,128,0),image):
                raise ValueError("Re-quantizing a saved output changed an observed pixel")
            Image.fromarray(result).save(output/method/file.name)
        predictions[file.name] = estimates
    return predictions


def reference_image(row, sources):
    la = np.asarray(prepare_face(sources/(row["animal"]+".png")))
    face, alpha = la[:,:,0], la[:,:,1]/255.
    axis = (np.arange(len(face))+.5)/len(face)
    field,_ = background(row["view"],SETTINGS[int(row["pattern"])-1],*np.meshgrid(axis,axis))
    return as_bytes(composite(field,face,alpha)), alpha >= .5


def edge_guesses(value, tie_break):
    value = value.astype(float)
    strength = np.hypot(ndimage.sobel(value,axis=0),ndimage.sobel(value,axis=1))
    return choose_points(strength,BUDGET,tie_break)


def shuffle_within_tones(result, image, seed):
    """Keep each tone's exact grayscale histogram and randomize positions within it."""
    rng = np.random.default_rng(seed)
    shuffled = result.copy()
    for tone in (64,192):
        pixels = image==tone
        shuffled[pixels] = rng.permutation(result[pixels])
    return shuffled


def grade(benchmark, sources, predictions, reconstruct=reference_image):
    manifest = [r for r in read_rows(benchmark/"answers/manifest.csv") if r["split"]=="development"]
    if {Path(r["file"]).name for r in manifest} != predictions.keys():
        raise ValueError("Expected one public prediction per development image")
    rows, profiles, examples, shuffled_rows = [], [], [], []
    for r in manifest:
        name = Path(r["file"]).name
        estimates = predictions[name]
        image = estimates["two_tone"]
        original, mask = reconstruct(r,sources)
        if not np.array_equal(display_bins(original,128,0),image):
            raise ValueError("Reference reconstruction and displayed input disagree")
        contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        xy = max(contours,key=cv2.contourArea)[:,0,:]
        reference = np.zeros_like(mask)
        reference[xy[:,1],xy[:,0]] = True
        flat = reference & (ndimage.maximum_filter(image,3)==ndimage.minimum_filter(image,3))
        lost = np.zeros_like(mask)
        if r["view"]=="wide_dark":
            lost = np.asarray(Image.open(benchmark/"answers"/(r["animal"]+"_wide_dark_lost.png")),dtype=bool)
        exterior = ndimage.distance_transform_edt(~mask)>3
        tie_break = np.random.default_rng(2026).random(image.shape)
        _,_,freq,band = rings(len(image))
        for method, result in {**estimates,"original_gray":original}.items():
            _,power = spectrum(result)
            active = usable_rings(power,band)
            slope = np.polyfit(np.log(freq[active]),np.log(power[active]),1)[0]
            for f,p in zip(freq[band],power[band]):
                profiles.append(dict(file=name,animal=r["animal"],view=r["view"],method=method,
                                     cycles_per_pixel=f,mean_power=p))
            if method not in METHODS:
                if method=="global_estimate" and abs(slope+1)>1e-8:
                    raise ValueError("In-band density of the unconstrained estimate missed the target")
                continue
            value = result.astype(float)
            guesses = edge_guesses(value,tie_break)
            if method=="two_tone" and not np.array_equal(guesses,predict(image)[0]):
                raise ValueError("Two-tone edge baseline disagrees with Step 2")
            metrics = measure(guesses,reference,flat,lost)
            if metrics["guesses"] != BUDGET:
                raise ValueError("Unequal number of edge guesses")
            error = np.square(value-original)
            stripe_contrast = None
            if r["view"] in ("stripes","wide_dark","rotated"):
                stripe_contrast = value[exterior & (image==192)].mean() - value[exterior & (image==64)].mean()
            rows.append(dict(file=name,animal=r["animal"],view=r["view"],method=method,
                             power_slope=slope,gray_rmse=np.sqrt(error.mean()),face_rmse=np.sqrt(error[mask].mean()),
                             exterior_stripe_contrast=stripe_contrast,**metrics))
        for seed in range(8):
            shuffled = shuffle_within_tones(estimates["local"],image,seed)
            points = edge_guesses(shuffled,tie_break)
            shuffled_rows.append(dict(file=name,animal=r["animal"],view=r["view"],seed=seed,
                                      **measure(points,reference,flat,lost)))
        if r["animal"] in ("09_platypus","06_pelican") and r["view"]=="wide_dark":
            label = r["animal"].split("_")[1].title()+" / wide dark"
            examples.append((label,name,estimates,original))
    return rows, profiles, examples, shuffled_rows


def summarize(rows, groups=None):
    if groups is None:
        groups = {"striped": ("stripes","wide_dark","rotated"), "wide_dark": ("wide_dark",), "plain": ("plain",)}
    summary = []
    for group, views in groups.items():
        for method in METHODS:
            data = [r for r in rows if r["method"]==method and r["view"] in views]
            def coverage(n,d):
                ratios = [100*r[n]/r[d] for r in data if r[d]]
                return np.mean(ratios) if ratios else None
            summary.append(dict(group=group,method=method,images=len(data),
                                mean_power_slope=np.mean([r["power_slope"] for r in data]),
                                gray_rmse=np.mean([r["gray_rmse"] for r in data]),
                                face_rmse=np.mean([r["face_rmse"] for r in data]),
                                outline_pct=coverage("covered","outline"),hidden_pct=coverage("flat_covered","flat"),
                                verified_dark_loss_pct=coverage("dark_lost_covered","dark_lost"),
                                exterior_stripe_contrast=np.mean([r["exterior_stripe_contrast"] for r in data])
                                if data[0]["exterior_stripe_contrast"] is not None else None))
    return summary


def plot(examples, profiles, output):
    fig, axes = plt.subplots(len(examples),5,figsize=(13.4,2.6*len(examples)),layout="constrained",squeeze=False,
                             gridspec_kw={"width_ratios":[1,1,1,1,1.4]})
    headings = ("Two-tone input","Whole-image filter","Local filter","Original grayscale","Spatial power density")
    for ax,title in zip(axes[0],headings):
        ax.set_title(title,fontsize=11)
    for panels,(label,name,estimates,original) in zip(axes,examples):
        panels[0].set_ylabel(label)
        for ax,im in zip(panels, [estimates[m] for m in METHODS]+[original]):
            ax.imshow(im,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.set(xticks=[],yticks=[])
        ax = panels[-1]
        for method,label,color in (("two_tone","Two-tone input","#424242"),("global","Global","#276bb0"),
                                   ("local","Local","#c76417"),("global_estimate","1/f target","#388465"),
                                   ("original_gray","Original grayscale","#982c82")):
            pts = [p for p in profiles if p["file"]==name and p["method"]==method]
            ax.loglog([p["cycles_per_pixel"] for p in pts],[p["mean_power"] for p in pts],color=color,
                      label=label,ls={"global_estimate":"--","original_gray":"-."}.get(method,"-"),
                      lw=2 if method=="original_gray" else 1.4)
        ax.set_xlabel("Cycles per pixel")
    handles, labels = axes[0,-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=5,fontsize=9,frameon=False)
    fig.savefig(output/"examples.png",dpi=150)
    plt.close(fig)


def run(benchmark, sources, output):
    predictions = make_predictions(benchmark,output)
    rows, profiles, examples, shuffled_rows = grade(benchmark,sources,predictions)
    write_csv(output/"local_shuffle.csv",shuffled_rows)
    write_csv(output/"per_image.csv",rows)
    write_csv(output/"spectra.csv",profiles)
    write_csv(output/"summary.csv",summarize(rows))
    plot(examples,profiles,output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--sources",type=Path,default=SOURCES)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/one_over_f_density")
    args = parser.parse_args()
    run(args.benchmark,args.sources,args.output)
