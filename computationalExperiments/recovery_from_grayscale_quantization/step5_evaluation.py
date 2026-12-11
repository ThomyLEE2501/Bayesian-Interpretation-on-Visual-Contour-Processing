"""Compare search with exhaustive decoding first, then grade the contours."""
from collections import Counter, defaultdict
import json

import matplotlib.pyplot as plt
import numpy as np

from .edge_chain_choices import grade_path, read_jsonl
from .make_outline_benchmark import write_csv
from .pre_step5_binding import NAMES, top
from .pre_step5_shapes import candidate_paths
from .score_local_curves import read_rows
from .step5_resonator import SETTINGS, exhaustive_choices, observations, save_json


def compare_search(source, output):
    predictions = read_jsonl(output/"predictions.jsonl")
    submitted = {(r["id"], r["seed"]):r for r in predictions}
    rows = []
    for seed, ids, vectors, _, _, products, scores in observations(source):
        if seed == 0:
            expected = exhaustive_choices(source, ids)
            if set(submitted) != set(expected) or len(submitted) != len(predictions):
                raise ValueError("Each marked gap needs one prediction per dictionary")
        readout = vectors @ products.T
        if not np.allclose(readout, scores - scores.mean(axis=1,keepdims=True), rtol=0, atol=1e-10):
            raise ValueError("The observation no longer represents the frozen scores")
        for trial_id, values in zip(ids, readout, strict=True):
            key = trial_id, seed
            best = {NAMES[j] for j in top(values)}
            if best != expected[key]:
                raise ValueError(f"Exhaustive winners changed for {key}")
            pred = submitted[key]
            choices = set(pred["winners"])
            if not choices.issubset(NAMES) or bool(choices) != (pred["status"]=="stable"):
                raise ValueError(f"Invalid resonator readout for {key}")
            rows.append(dict(id=trial_id, seed=seed, status=pred["status"], rounds=pred["rounds"],
                             recovered="|".join(sorted(choices)), exhaustive="|".join(sorted(best)),
                             exact_set=int(choices == best), any_supported=int(bool(choices & best)),
                             stable_outside_best=int(bool(choices) and choices.isdisjoint(best)),
                             tied=int(len(choices)>1), changed_after_first=int(pred["trace"][0]!=pred["trace"][-1])))
    write_csv(output/"search_comparison.csv", rows)
    return rows


def bounds(choices, valid):
    """All tied choices pass for the lower count, at least one for the upper count."""
    return int(bool(choices) and choices <= valid), int(bool(choices & valid))


def contour_outcome(choices, best, valid):
    """Assign one outcome per portrait so losses and gains can be reconciled."""
    if not valid:
        return "no_passing_candidate"
    if not choices:
        return "unsettled"
    lo, hi = bounds(choices, valid)
    ref_lo, ref_hi = bounds(best, valid)
    if lo != hi or ref_lo != ref_hi:
        return "mixed_tie"
    if lo and ref_lo:
        return "both_pass"
    if ref_lo:
        return "search_loss"
    if lo:
        return "search_gain"
    return "same_miss" if choices == best else "different_miss"


def reference_paths(source, ids):
    trials = read_jsonl(source/"trials.jsonl")
    keys = read_jsonl(source/"answers.jsonl")
    trials_by_id = {t["id"]:t for t in trials}
    answers = {k["id"]:k for k in keys}
    if set(answers) != ids or set(trials_by_id) != ids or len(keys) != len(ids) or len(trials) != len(ids):
        raise ValueError("Grading keys, trials and predictions must agree exactly")
    valid = {}
    for i,k in answers.items():
        if "arc" in k:
            tip = k["correct"]
            trial = trials_by_id[i]
            paths = candidate_paths(np.asarray(trial["anchor"]),np.asarray(trial[tip]))
            valid[i] = {tip+"/"+name for name,path in paths if grade_path(path,k["arc"])[1]}
    return answers, valid


def grade_contours(source, search, output):
    keys, passing = reference_paths(source, {r["id"] for r in search})
    totals = defaultdict(Counter)
    pairs = defaultdict(list)
    graded = []
    for r in search:
        i, seed = r["id"], r["seed"]
        k = keys[i]
        chosen = set(r["recovered"].split("|")) if r["recovered"] else set()
        best = set(r["exhaustive"].split("|"))
        correct_tip = {n for n in NAMES if n.startswith(k["correct"]+"/")}
        stats = Counter(trials=1, stable=int(r["status"]=="stable"), cycle=int(r["status"]=="cycle"),
                        limit=int(r["status"]=="limit"), rounds=r["rounds"])
        for field in ("exact_set","any_supported","stable_outside_best","tied","changed_after_first"):
            stats[field] = r[field]
        for prefix, choices in (("",chosen), ("exhaustive_",best)):
            stats[prefix+"tip_min"], stats[prefix+"tip_max"] = bounds(choices, correct_tip)
            if i in passing:
                stats[prefix+"joint_min"], stats[prefix+"joint_max"] = bounds(choices, passing[i])
        row = dict(**r, correct_tip=k["correct"], animal=k.get("animal",""), view=k.get("view",""),
                   pair=k.get("pair",""))
        if i in passing:
            groups = ("portraits", k["animal"])
            outcome = contour_outcome(chosen, best, passing[i])
            row.update(passing_shapes="|".join(sorted(passing[i])), outcome=outcome)
            for name in ("no_passing_candidate","unsettled","mixed_tie","both_pass","search_loss",
                         "search_gain","same_miss","different_miss"):
                stats[name] = int(outcome==name)
        else:
            groups = ("controls",)
            pairs[seed,k["pair"]].append(stats["tip_min"])
        for group in groups:
            totals[group,seed].update(stats)
        row.update({f:n for f,n in stats.items() if f.endswith(("_min","_max"))})
        graded.append(row)
    for (seed,_), correct in pairs.items():
        if len(correct) != 2:
            raise ValueError("A synthetic pair requires two marked gaps")
        totals["controls",seed]["pairs"] += 1
        totals["controls",seed]["both_tips_correct"] += int(all(correct))
    summary = [dict(group=g, seed=s, **counts) for (g,s),counts in sorted(totals.items())]
    write_csv(output/"graded_trials.csv", graded)
    write_csv(output/"summary.csv", summary)
    return summary


def plot_examples(source, output):
    """Illustrate the first dictionary with both a gain and a loss, using three animals."""
    rows = read_rows(output/"graded_trials.csv")
    examples = []
    for seed in SETTINGS["seeds"]:
        examples = []
        for outcome in ("search_gain","search_loss","same_miss"):
            example = next((r for r in rows if r["seed"]==str(seed) and r["outcome"]==outcome
                            and r["animal"] not in {x["animal"] for x in examples}
                            and r["tied"]=="0" and "|" not in r["exhaustive"]
                            and (outcome != "same_miss" or r["tip_min"]=="1")), None)
            if example is None:
                break
            examples.append(example)
        if len(examples) == 3:
            break
    if len(examples) != 3:
        return
    trials = {t["id"]:t for t in read_jsonl(source/"trials.jsonl")}
    keys = {k["id"]:k for k in read_jsonl(source/"answers.jsonl")}
    fig, axes = plt.subplots(3,4,figsize=(10,8.2),layout="constrained")
    for ax, title in zip(axes[0], ("Marked gap","Exhaustive choice","Resonator choice","Reference for grading")):
        ax.set_title(title,fontsize=11)
    with np.load(source/"images.npz") as images:
        for panels,r in zip(axes,examples):
            i = r["id"]
            t, k = trials[i], keys[i]
            cx, cy = t["center"]
            span = t["radius"] + 10
            image = images[i]
            left = np.clip(cx-span,0,image.shape[1]-2*span) - .5
            upper = np.clip(cy-span,0,image.shape[0]-2*span) - .5
            for ax in panels:
                ax.imshow(image,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
                ax.set(xticks=[],yticks=[])
                if ax != panels[0]:
                    ax.set(xlim=(left,left+2*span),ylim=(upper+2*span,upper))
            panels[0].add_patch(plt.Rectangle((left,upper),2*span,2*span,fill=False,ec="#14655d",lw=2))
            panels[0].set_ylabel(k["animal"].split("_",1)[1].title(),fontsize=11)
            panels[0].set_xlabel(k["view"].replace("_"," ").capitalize()+"  /  "+i.split("_")[1])
            for ax,field,color in zip(panels[1:3],("exhaustive","recovered"),("#134d95","#ad4300")):
                tip,shape = r[field].split("/")
                paths = dict(candidate_paths(np.asarray(t["anchor"]),np.asarray(t[tip])))
                ax.plot(*paths[shape].T,color=color,lw=2.5)
                passed = r[field] in r["passing_shapes"].split("|")
                label = f"bow {float(shape[4:]):+.0%}" if shape.startswith("bow_") else shape
                ax.set_xlabel(f"{tip} · {label} · {'pass' if passed else 'miss'}")
            panels[3].plot(*np.asarray(k["arc"]).T,color="#09695c",lw=2.5)
            panels[3].set_xlabel("Correct tip "+k["correct"])
    fig.suptitle(f"Same twelve candidates, two ways to choose   /   Vector dictionary {seed}", fontsize=13)
    fig.savefig(output/"examples.png",dpi=145)
    plt.close(fig)


def evaluate(inputs, output):
    if json.loads((output/"settings.json").read_text(encoding="utf-8")) != SETTINGS:
        raise ValueError("The saved settings differ from the current resonator")
    search = compare_search(inputs/"pre_step5", output)
    summary = grade_contours(inputs/"edge_chain_choices",search,output)
    controls = [r for r in read_rows(output/"control_summary.csv") if r["seed"]=="all"]
    known = {r["kind"]:{k:int(n) for k,n in r.items() if k not in ("kind","seed")} for r in controls}
    portraits = [r for r in summary if r["group"]=="portraits"]
    totals = Counter()
    for row in portraits:
        totals.update({k:v for k,v in row.items() if k not in ("group","seed")})
    result = dict(known_inputs=known,
                  search_status=dict(Counter(r["status"] for r in search)),
                  rounds_to_stop=dict(Counter(r["rounds"] for r in search)),
                  grouping_controls=[r for r in summary if r["group"]=="controls"],
                  portrait_runs_across_dictionaries=totals, portraits_by_seed=portraits)
    save_json(output/"results.json",result)
    plot_examples(inputs/"edge_chain_choices",output)
    return result
