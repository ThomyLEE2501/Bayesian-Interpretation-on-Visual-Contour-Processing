"""Measure the spatial power density of five generated scenes and six development portraits."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .make_animal_face_stimuli import display_bins, prepare_face
from .make_outline_benchmark import DEFAULT_OUTPUT, DEVELOPMENT, ROOT, SOURCES, write_csv
from .one_over_f_backgrounds import original_scene
from .one_over_f_density import PATCH, STRIDE, reference_image
from tools.plot_spectral_density import STAGES, describe, plot_comparison
from .score_local_curves import read_rows


ASSETS = ROOT/"assets/grayscale_images/natural_scenes"
OUTPUT = ROOT/"outputs/natural_scene_spectra"


def scene_assets(name):
    with Image.open(ASSETS/"source_originals"/(name+".png")) as source:
        if source.width != source.height:
            raise ValueError(f"Expected square generated source for {name}")
        original = source.convert("L").resize((128,128),Image.Resampling.LANCZOS)
    gray = np.asarray(original)
    binary = display_bins(gray,128,0)
    for directory,im in (("preQuantized",gray),("Quantized",binary)):
        folder = ASSETS/directory
        folder.mkdir(exist_ok=True)
        Image.fromarray(im).save(folder/(name+".png"))
    return gray,binary


def patch_comparison(group, name, gray, binary, valid):
    """Use the same spatial windows before and after thresholding; report flat exclusions."""
    rows = []
    for y in range(0,len(gray)-PATCH+1,STRIDE):
        for x in range(0,len(gray)-PATCH+1,STRIDE):
            area = np.s_[y:y+PATCH,x:x+PATCH]
            if not valid[area].all():
                continue
            for stage,im in zip(STAGES,(gray,binary)):
                measured = describe(im[area])
                metrics = measured[0] if measured else dict(slope=None,distance_to_minus_one=None,target_rms_db=None)
                rows.append(dict(group=group,name=name,x=x,y=y,stage=stage,**metrics))
    return rows


def group_summary(rows):
    # Average within each animal or scene first, so repeated views/windows do not get extra votes.
    results = []
    for group,stage in sorted({(r["group"],r["stage"]) for r in rows}):
        group_rows = [r for r in rows if (r["group"],r["stage"])==(group,stage)]
        usable = [r for r in group_rows if r["slope"] is not None]
        names = sorted({r["name"] for r in usable})
        result = dict(group=group,stage=stage,images_or_animals=len(names),eligible_measurements=len(group_rows),
                      usable_measurements=len(usable))
        for key in ("slope","distance_to_minus_one","target_rms_db"):
            result["mean_"+key] = np.mean([np.mean([r[key] for r in usable if r["name"]==name]) for name in names])
        results.append(result)
    return results


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    whole, patches, profiles, examples, scene_rows = [], [], [], [], []
    names = [s["category"] for s in json.loads((ASSETS/"generation.json").read_text(encoding="utf-8"))["scenes"]]
    for name in names:
        gray,binary = scene_assets(name)
        measurements = []
        for stage,im in zip(STAGES,(gray,binary)):
            measured = describe(im)
            if measured is None:
                raise ValueError(f"{name}/{stage} has insufficient power for the fixed frequency band")
            metrics,f,p,c = measured
            measurements.append(measured)
            record = dict(group="scenes_whole",name=name,view="full_frame",stage=stage,**metrics)
            whole.append(record)
            scene_rows.append(dict(**record,mean_gray=float(im.mean()),fraction_below_128=float((im<128).mean())))
            profiles.extend(dict(scene=name,stage=stage,cycles_per_pixel=h,power=v,target_scale=c) for h,v in zip(f,p))
        patches.extend(patch_comparison("scene_windows",name,gray,binary,np.ones(gray.shape,bool)))
        examples.append((name.replace("_"," ").title(),gray,binary,measurements))
    manifest = read_rows(DEFAULT_OUTPUT/"answers/manifest.csv")
    for animal in DEVELOPMENT:
        with Image.open(SOURCES/(animal+".png")) as source:
            if "A" not in source.getbands():
                raise ValueError("Portraits require an opacity channel")
        la = np.asarray(prepare_face(SOURCES/(animal+".png")))
        face,alpha = la[:,:,0],la[:,:,1]
        patches.extend(patch_comparison("face_interior_windows",animal,face,display_bins(face,128,0),alpha>=.95*255))
        for row in [r for r in manifest if r["animal"]==animal and r["view"]!="plain"]:
            original,_ = reference_image(row,SOURCES)
            for stage,im in zip(STAGES,(original,display_bins(original,128,0))):
                whole.append(dict(group="faces_striped",name=animal,view=row["view"],stage=stage,**describe(im)[0]))
        for view in ("uniform_dark","uniform_light"):
            original,_ = original_scene(dict(animal=animal,view=view),SOURCES)
            for stage,im in zip(STAGES,(original,display_bins(original,128,0))):
                whole.append(dict(group="faces_uniform",name=animal,view=view,stage=stage,**describe(im)[0]))
    write_csv(OUTPUT/"scene_scores.csv",scene_rows)
    write_csv(OUTPUT/"spectra.csv",profiles)
    write_csv(OUTPUT/"whole_image_scores.csv",whole)
    write_csv(OUTPUT/"window_scores.csv",patches)
    write_csv(OUTPUT/"group_summary.csv",group_summary(whole+patches))
    plot_comparison(examples,OUTPUT/"comparison.png")


if __name__=="__main__":
    run()
