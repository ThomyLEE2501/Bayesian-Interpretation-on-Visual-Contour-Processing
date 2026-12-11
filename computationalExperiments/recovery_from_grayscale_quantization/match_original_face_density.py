"""Filter two-tone portraits using the radial power density of a pre-quantized portrait."""
import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from tools.plot_spectral_density import rings, spectrum, usable_rings
from .make_animal_face_stimuli import display_bins
from .make_outline_benchmark import DEFAULT_OUTPUT, DEVELOPMENT, ROOT, SOURCES, write_csv
from .one_over_f_backgrounds import original_scene
from .one_over_f_density import edge_guesses, keep_observed_bins, reference_image, shape_density
from .run_stripe_interruptions import BUDGET, measure
from .score_local_curves import read_rows


EXAMPLES = (("09_platypus","wide_dark"), ("06_pelican","wide_dark"),
            ("07_snake","uniform_dark"), ("03_cat","ramp_down"))
DRAW = ("two_tone", "own_band", "own_full", "original")
COLORS = ("#435563", "#c96519", "#146eaa", "#962981")


def fit_slope(power, frequency, band):
    active = usable_rings(power, band)
    return float(np.polyfit(np.log(frequency[active]),np.log(power[active]),1)[0])


def match_power(coeff, input_power, target, selected):
    """Use one nonnegative gain per measured ring. Preserve mean and unmeasured rings."""
    size = len(coeff)//2
    labels, _, frequency, _ = rings(size)
    active = usable_rings(input_power, selected & (frequency>0))
    gain = np.ones_like(input_power)
    gain[active] = np.sqrt(target[active]/input_power[active])
    result = np.fft.ifft2(coeff*gain[labels]).real[:size,:size]
    return result, active


def load_cases():
    simple = ROOT/"outputs/one_over_f_density/simple_backgrounds/inputs"
    cases = []
    for source in (DEFAULT_OUTPUT, simple):
        for row in read_rows(source/"answers/manifest.csv"):
            # The old plain view is the same gray-160 scene as uniform_light.
            if row["split"]!="development" or row["view"]=="plain":
                continue
            with Image.open(source/row["file"]) as image:
                binary = np.asarray(image.convert("L"))
            cases.append((row["animal"],row["view"],int(row.get("pattern",0)),binary))
    return cases


def reconstruct(animal, view, pattern):
    row = dict(animal=animal,view=view,pattern=pattern)
    return reference_image(row,SOURCES) if pattern else original_scene(row,SOURCES)


@lru_cache(maxsize=256)
def donor_power(animal, view, pattern):
    # Rebuild the donor with the recipient's field, including its stripe spacing and rotation.
    gray,_ = reconstruct(animal,view,pattern)
    return spectrum(gray)[1]


def power_targets(animal, view, pattern, observed, own):
    _,counts,f,band = rings(128)
    full = f>0
    energy = counts[band] @ own[band]
    # These two controls receive the same original in-band power as the own-band filter.
    yield "contrast_band", animal, observed*(energy/(counts[band]@observed[band])), band
    smooth = np.zeros_like(own)
    smooth[band] = f[band]**fit_slope(own,f,band)
    smooth[band] *= energy/(counts[band]@smooth[band])
    yield "slope_band", animal, smooth, band
    yield "contrast_full", animal, observed*((counts[full]@own[full])/(counts[full]@observed[full])), full
    yield "own_coarse", animal, own, full & (f<f[band].min())
    yield "own_fine", animal, own, f>f[band].max()
    for which,selection in (("band",band),("full",full)):
        yield "own_"+which, animal, own, selection
        for other in DEVELOPMENT:
            if other!=animal:
                yield "other_"+which, other, donor_power(other,view,pattern), selection


def test_case(animal, view, pattern, binary, output):
    original,mask = reconstruct(animal,view,pattern)
    if not np.array_equal(display_bins(original,128,0),binary):
        raise ValueError(f"Grayscale reference does not reproduce {animal}/{view}")
    coeff, observed = spectrum(binary)
    _, own = spectrum(original)
    _, _, f, band = rings(len(binary))
    tie_break = np.random.default_rng(2026).random(binary.shape)
    contours, _ = cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    xy = max(contours,key=cv2.contourArea)[:,0,:]
    outline = np.zeros_like(mask)
    outline[xy[:,1],xy[:,0]] = True
    flat = outline & (ndimage.maximum_filter(binary,3)==ndimage.minimum_filter(binary,3))
    dark_lost = np.zeros_like(mask)
    if view=="wide_dark":
        with Image.open(DEFAULT_OUTPUT/"answers"/(animal+"_wide_dark_lost.png")) as im:
            dark_lost = np.asarray(im,dtype=bool)
    group = "striped" if pattern else ("uniform" if view.startswith("uniform") else "gradient")
    details, profiles = [], []
    panels = {"original":original,"two_tone":binary}

    def score(method, donor, raw, target=None, active=None):
        result = keep_observed_bins(raw,binary)
        if not np.array_equal(display_bins(result,128,0),binary):
            raise ValueError("Filtered output must reproduce every observed tone")
        _, power = spectrum(result)
        counts = measure(edge_guesses(result,tie_break),outline,flat,dark_lost)
        if counts["guesses"]!=BUDGET:
            raise ValueError("Unequal edge guess budgets")
        diff = result.astype(float)-original
        rms_db = np.sqrt(np.mean((10*np.log10(power[band]/own[band]))**2))
        row = dict(animal=animal,view=view,group=group,method=method,donor=donor,
                   original_slope=fit_slope(own,f,band),output_slope=fit_slope(power,f,band),
                   spectrum_error_db=rms_db,gray_rmse=np.sqrt(np.mean(diff**2)),
                   face_rmse=np.sqrt(np.mean(diff[mask]**2)),**counts,
                   outline_pct=100*counts["covered"]/counts["outline"],
                   hidden_pct=100*counts["flat_covered"]/counts["flat"] if counts["flat"] else None)
        if target is not None:
            raw_power = spectrum(raw)[1]
            raw_error = np.max(np.abs(raw_power[active]-target[active])/
                               np.maximum(target[active],target[active].max()*1e-12))
            if raw_error>1e-6 or abs(raw.mean()-binary.mean())>1e-8:
                raise ValueError("Raw density match or preservation of the input mean failed")
            row.update(matched_rings=int(active.sum()),raw_max_relative_power_error=raw_error,
                       raw_bin_conflict_pct=100*np.mean((raw>=127.5)!=(binary>=128)))
        details.append(row)
        if method in ("own_band","own_full"):
            path = output/method/view
            path.mkdir(parents=True,exist_ok=True)
            Image.fromarray(result).save(path/(animal+".png"))
            panels[method] = result
        if method in DRAW:
            profiles.extend(dict(animal=animal,view=view,method=method,cycles_per_pixel=h,power=p)
                            for h,p in zip(f[band],power[band]))

    score("two_tone","",binary)
    score("one_over_f","",shape_density(binary)[0])
    for method,donor,target,selection in power_targets(animal,view,pattern,observed,own):
        raw, active = match_power(coeff,observed,target,selection)
        score(method,donor,raw,target,active)
    profiles.extend(dict(animal=animal,view=view,method="original",cycles_per_pixel=h,power=p)
                    for h,p in zip(f[band],own[band]))
    return details, profiles, panels


def summarize(rows):
    # First average the five donor controls for the same input. Each image has one vote.
    metrics = ("original_slope","output_slope","spectrum_error_db","gray_rmse","face_rmse","outline_pct","hidden_pct")
    cases = defaultdict(list)
    for r in rows:
        cases[r["group"],r["animal"],r["view"],r["method"]].append(r)
    per_image = []
    for (group,animal,view,method),values in cases.items():
        means = {}
        for key in metrics:
            present = [r[key] for r in values if r[key] is not None]
            means[key] = np.mean(present) if present else None
        per_image.append(dict(group=group,animal=animal,view=view,method=method,**means))
    summary = []
    for group in ("striped","uniform","gradient","all"):
        for method in dict.fromkeys(r["method"] for r in rows):
            subset = [r for r in per_image if r["method"]==method and (group=="all" or r["group"]==group)]
            summary.append(dict(group=group,method=method,images=len(subset),
                                **{k:np.mean([r[k] for r in subset if r[k] is not None]) for k in metrics}))
    return per_image,summary


def plot_examples(examples,profiles,output):
    fig,axes = plt.subplots(len(EXAMPLES),5,figsize=(13,2.1*len(EXAMPLES)+.6),layout="constrained",
                            gridspec_kw={"width_ratios":[1,1,1,1,1.75]})
    titles = ("Two-tone input","Match 4–16 px","Match all scales","Original grayscale","Spatial power density")
    for ax,title in zip(axes[0],titles):
        ax.set_title(title,fontsize=11)
    for panels,key in zip(axes,EXAMPLES):
        animal,view = key
        panels[0].set_ylabel(animal.split("_")[1].title()+" / "+view.replace("_"," "))
        chart = panels[-1]
        fits = []
        for ax,method,color in zip(panels[:4],DRAW,COLORS):
            ax.imshow(examples[key][method],cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.set(xticks=[],yticks=[])
            selected = [p for p in profiles if (p["animal"],p["view"],p["method"])==(animal,view,method)]
            f = [p["cycles_per_pixel"] for p in selected]
            power = [p["power"] for p in selected]
            fits.append(np.polyfit(np.log(f),np.log(power),1)[0])
            style = "-." if method=="original" else "-"
            chart.loglog(f,power,style,color=color,lw=1.6,label=titles[len(fits)-1])
        chart.set_xlabel("Fitted slopes in column order\n"+"     ".join(f"{s:.2f}" for s in fits),fontsize=9)
        chart.set_xticks([1/16,1/8,1/4],["1/16","1/8","1/4"])
        chart.tick_params(axis="x",which="minor",labelbottom=False)
    handles,labels = axes[0,-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,frameon=False)
    fig.supxlabel("Spatial frequency in cycles per pixel",fontsize=10)
    fig.savefig(output/"examples.png",dpi=145)
    plt.close(fig)


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    details,profiles,examples = [],[],{}
    cases = load_cases()
    if len({(a,v) for a,v,_,_ in cases})!=54 or len(cases)!=54:
        raise ValueError("Expected nine distinct fields for each of six development portraits")
    for animal,view,pattern,binary in cases:
        rows,curves,images = test_case(animal,view,pattern,binary,output)
        details.extend(rows)
        profiles.extend(curves)
        if (animal,view) in EXAMPLES:
            examples[animal,view] = images
    per_image,summary = summarize(details)
    for name,rows in (("donor_scores",details),("per_image",per_image),("summary",summary),("spectra",profiles)):
        write_csv(output/(name+".csv"),rows)
    plot_examples(examples,profiles,output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/original_face_density")
    run(parser.parse_args().output)
