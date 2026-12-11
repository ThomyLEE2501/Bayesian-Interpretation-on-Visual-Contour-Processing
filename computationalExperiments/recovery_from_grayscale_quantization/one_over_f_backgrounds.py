"""Compare the frozen 1/f power filters on uniform fields and single linear ramps."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .grayscale_fields import composite
from .make_animal_face_stimuli import display_bins, prepare_face
from .make_outline_benchmark import DEVELOPMENT, ROOT, SOURCES, as_bytes, write_csv
from .one_over_f_density import METHODS, grade, keep_observed_bins, local_filter, make_predictions, plot, shape_density, summarize


VIEWS = ("uniform_dark","uniform_light","ramp_right","ramp_left","ramp_down","ramp_up")
GROUPS = {"uniform": VIEWS[:2], "gradient": VIEWS[2:]}


def background_field(view, size, dark=95., light=160.):
    if view == "uniform_dark":
        return np.full((size,size),dark)
    if view == "uniform_light":
        return np.full((size,size),light)
    if view not in VIEWS[2:]:
        raise ValueError(f"Unknown ramp direction {view}")
    line = np.linspace(dark,light,size)
    if view in ("ramp_left","ramp_up"):
        line = line[::-1]
    grid = np.tile(line,(size,1))
    return grid.T if view in ("ramp_up","ramp_down") else grid


def original_scene(row, sources):
    la = np.asarray(prepare_face(sources/(row["animal"]+".png")))
    alpha = la[:,:,1]/255.
    field = background_field(row["view"],len(alpha))
    return as_bytes(composite(field,la[:,:,0],alpha)), alpha>=.5


def build_scenes(benchmark, sources):
    stimuli = benchmark/"stimuli/development"
    answers = benchmark/"answers"
    stimuli.mkdir(parents=True,exist_ok=True)
    answers.mkdir(exist_ok=True)
    cases = [(a,v) for a in DEVELOPMENT for v in VIEWS]
    manifest = []
    for i,index in enumerate(np.random.default_rng(172).permutation(len(cases))):
        animal,view = cases[index]
        name = f"image_{i:03d}.png"
        row = dict(file="stimuli/development/"+name, animal=animal, view=view, split="development")
        scene,_ = original_scene(row,sources)
        Image.fromarray(display_bins(scene,128,0)).save(stimuli/name)
        manifest.append(row)
    write_csv(answers/"manifest.csv",manifest)
    return manifest


def background_controls(output):
    """Pure fields expose any structure introduced by the filter without a face."""
    directory = output/"background_only"
    directory.mkdir(exist_ok=True)
    results = []
    for view in VIEWS:
        original = as_bytes(background_field(view,128))
        image = display_bins(original,128,0)
        global_estimate,_ = shape_density(image)
        local_estimate,_ = local_filter(image)
        Image.fromarray(original).save(directory/(view+"_original.png"))
        for method,estimate in zip(METHODS,(image,global_estimate,local_estimate)):
            result = keep_observed_bins(estimate,image)
            Image.fromarray(result).save(directory/(view+"_"+method+".png"))
            if not np.array_equal(image,display_bins(result,128,0)):
                raise ValueError("Background control changed quantization bins")
            results.append(dict(view=view,method=method,displayed_tones=len(np.unique(image)),
                                output_gray_levels=len(np.unique(result)),pixels_changed=int(np.sum(result!=image)),
                                gray_rmse=np.sqrt(np.square(result.astype(float)-original).mean())))
    # Two physically different monotone ramps give exactly the same observed step.
    for view in VIEWS[2:]:
        narrow = as_bytes(background_field(view,128))
        broad = as_bytes(background_field(view,128,64,191))
        if np.array_equal(narrow,broad) or not np.array_equal(display_bins(narrow,128,0),display_bins(broad,128,0)):
            raise ValueError("Expected ambiguous source ramps for this two-tone field")
    write_csv(output/"background_only.csv",results)


def run(sources, output):
    benchmark = output/"inputs"
    manifest = build_scenes(benchmark,sources)
    predictions = make_predictions(benchmark,output)
    rows, profiles, _, shuffled = grade(benchmark,sources,predictions,reconstruct=original_scene)
    write_csv(output/"per_image.csv",rows)
    write_csv(output/"spectra.csv",profiles)
    write_csv(output/"local_shuffle.csv",shuffled)
    write_csv(output/"summary.csv",summarize(rows,GROUPS))
    animals = []
    for animal in DEVELOPMENT:
        subset = [r for r in rows if r["animal"]==animal]
        animals.extend(dict(animal=animal,**r) for r in summarize(subset,GROUPS))
    write_csv(output/"by_animal.csv",animals)
    examples = []
    for animal,view in (("07_snake","uniform_dark"),("07_snake","ramp_right"),
                        ("03_cat","uniform_light"),("03_cat","ramp_down")):
        row = next(r for r in manifest if (r["animal"],r["view"])==(animal,view))
        name = Path(row["file"]).name
        original,_ = original_scene(row,sources)
        label = animal.split("_")[1].title()+" / "+view.replace("_"," ")
        examples.append((label,name,predictions[name],original))
    plot(examples,profiles,output)
    background_controls(output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path,default=SOURCES)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/one_over_f_density/simple_backgrounds")
    args = parser.parse_args()
    run(args.sources,args.output)
