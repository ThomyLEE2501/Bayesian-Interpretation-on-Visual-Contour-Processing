"""Blindly enumerate twelve paths per marked gap, then grade using a separate answer file."""
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

from .edge_chain_choices import bridge, grade_path, read_jsonl, visible_runs, write_jsonl
from .make_outline_benchmark import write_csv
from .matched_chain_scores import MatchedScores, SCORERS, local_match, route_evidence
from .run_curved_connections import BOWS, path_geometry
from .score_local_curves import read_rows


def candidate_paths(anchor, target, *, allow_missing_cubic=False):
    aligned = bridge(anchor, target)
    if aligned is None:
        if not allow_missing_cubic:
            raise ValueError("The supplied traces do not support an aligned cubic")
    else:
        yield "cubic", aligned[0]
    for bow in BOWS:
        path, _ = path_geometry(anchor[0], target[0], bow)
        yield ("straight" if bow == 0 else f"bow_{bow:+.1f}"), path


def halves(path):
    # Both path generators sample uniformly in their parameter from 0 to 1.
    n = len(path)
    mid = n // 2
    if n % 2:
        return path[:mid+1], path[mid:][::-1]
    midpoint = (path[mid-1] + path[mid]) / 2
    return np.vstack((path[:mid], midpoint)), np.vstack((path[mid:][::-1], midpoint))


def path_bend_scores(anchor, target, path, scores):
    left, right = halves(path)
    return (local_match(anchor, left, scores, True)[0] +
            local_match(target, right, scores, True)[0]) / 2


def ranked(rows, scorer):
    scores = np.array([r[scorer] for r in rows])
    ranking = np.sort(scores)
    winners = [r["destination"] + "/" + r["shape"] for r,s in zip(rows,scores) if ranking[-1]-s <= 1e-8]
    return winners, float(ranking[-1] - ranking[-2])


def predict_shapes(source, output):
    """This stage reads only displayed rasters and the supplied visible chains."""
    trials = read_jsonl(source/"trials.jsonl")
    scores = MatchedScores()
    all_rows, decisions = [], []
    with np.load(source/"images.npz") as images:
        if len(trials) != len(images.files) or {t["id"] for t in trials} != set(images.files):
            raise ValueError("Public trial and image IDs must agree")
        for t in trials:
            image = images[t["id"]]
            center, radius = np.array(t["center"]), t["radius"]
            anchor = np.array(t["anchor"])
            runs = visible_runs(image, center, radius)
            rows = []
            for c in "AB":
                target = np.array(t[c])
                span = scores.positions((anchor[0]-target[0]) / (2*radius))
                route, _, _ = route_evidence(anchor,target,runs,center,radius,image.shape,scores)
                for name, path in candidate_paths(anchor,target):
                    bend = path_bend_scores(anchor, target, path, scores)
                    total = (span + bend + route)/3
                    rows.append(dict(id=t["id"], destination=c, shape=name, **dict(zip(SCORERS,total))))
            all_rows.extend(rows)
            for scorer in SCORERS:
                for menu in ("A", "B", "joint"):
                    eligible = [r for r in rows if menu == "joint" or r["destination"] == menu]
                    winners, margin = ranked(eligible,scorer)
                    decisions.append(dict(id=t["id"], scorer=scorer, menu=menu, winners=winners, margin=margin))
    write_csv(output/"shape_scores.csv", all_rows)
    write_jsonl(output/"shape_decisions.jsonl", decisions)


def grade_shapes(source, output):
    trials = {t["id"]:t for t in read_jsonl(source/"trials.jsonl")}
    keys = read_jsonl(source/"answers.jsonl")
    decisions = read_jsonl(output/"shape_decisions.jsonl")
    submitted = {(r["id"],r["scorer"],r["menu"]):r for r in decisions}
    expected = {(i,s,m) for i in trials for s in SCORERS for m in ("A","B","joint")}
    if set(submitted) != expected or len(decisions) != len(expected) or {k["id"] for k in keys} != set(trials):
        raise ValueError("Missing or repeated public decisions or mismatched key IDs")
    all_grades, outcome = [], []
    groups = defaultdict(Counter)
    for k in keys:
        if "arc" not in k:
            continue
        i, correct = k["id"], k["correct"]
        t = trials[i]
        anchor, target = np.asarray(t["anchor"]), np.asarray(t[correct])
        valid = set()
        for shape,path in candidate_paths(anchor,target):
            error, good = grade_path(path,k["arc"])
            if good:
                valid.add(correct + "/" + shape)
            all_grades.append(dict(id=i, animal=k["animal"], view=k["view"], destination=correct,
                                   shape=shape, mean_distance=error, passes=int(good)))
        cubic_ok = correct + "/cubic" in valid
        for scorer in SCORERS:
            conditional = submitted[i,scorer,correct]
            joint = submitted[i,scorer,"joint"]
            winners, joint_winners = set(conditional["winners"]), set(joint["winners"])
            joint_tips = {s.split("/")[0] for s in joint_winners}
            counts = dict(trials=1, any_shape=int(bool(valid)), cubic=int(cubic_ok),
                          conditional_min=int(winners <= valid), conditional_max=int(bool(winners & valid)),
                          conditional_ties=int(len(winners)>1), joint_min=int(joint_winners <= valid),
                          joint_max=int(bool(joint_winners & valid)), joint_ties=int(len(joint_winners)>1),
                          destination_min=int(joint_tips == {correct}), destination_max=int(correct in joint_tips),
                          rescued_cubic=int(not cubic_ok and winners <= valid),
                          spoiled_cubic=int(cubic_ok and not winners & valid),
                          agrees_direct_joint=int(joint_winners == set(submitted[i,"direct","joint"]["winners"])))
            for group in ("all", k["animal"]):
                groups[group,scorer].update(counts)
            outcome.append(dict(id=i, animal=k["animal"], view=k["view"], scorer=scorer, correct=correct,
                                available=len(valid), given_tip_choices="|".join(sorted(winners)),
                                joint_choices="|".join(sorted(joint_winners)), joint_margin=joint["margin"],
                                given_tip_margin=conditional["margin"], **counts))
    summary = [dict(group=g,scorer=s,**v) for (g,s),v in sorted(groups.items())]
    write_csv(output/"shape_reference_grades.csv", all_grades)
    write_csv(output/"shape_graded_choices.csv", outcome)
    write_csv(output/"shape_summary.csv", summary)
    return summary


def check_cubic_replay(matched_source, output):
    """The shared cubic is an exact numerical cross-check on all nine score columns."""
    frozen = {(r["id"],r["scorer"]):r for r in read_rows(matched_source/"predictions.csv") if r["order"]=="ordered"}
    n = 0
    for r in read_rows(output/"shape_scores.csv"):
        if r["shape"] == "cubic":
            for scorer in SCORERS:
                original = frozen[r["id"],scorer]["score_"+r["destination"]]
                if abs(float(r[scorer]) - float(original)) > 1e-8:
                    raise ValueError("Cubic scores disagree with the original Step 4 rule")
                n += 1
    if n != 2 * len(frozen):
        raise ValueError("Every original cubic score must be replayed")
    return n


def plot_shape_choices(source, output):
    """First recorded seed-zero example of each outcome, using different animals."""
    rows = [r for r in read_rows(output/"shape_graded_choices.csv") if r["scorer"] == "vsa_0"]
    recovered = next((r for r in rows if r["rescued_cubic"]=="1"), None)
    if recovered is None:
        return
    missed = next((r for r in rows if r["spoiled_cubic"]=="1" and r["animal"]!=recovered["animal"]), None)
    if missed is None:
        return
    trials = {r["id"]:r for r in read_jsonl(source/"trials.jsonl")}
    keys = {r["id"]:r for r in read_jsonl(source/"answers.jsonl")}
    fig, axes = plt.subplots(2,3,figsize=(8.5,5.5),layout="constrained")
    with np.load(source/"images.npz") as images:
        for panels,row in zip(axes,(recovered,missed)):
            t, k = trials[row["id"]], keys[row["id"]]
            paths = dict(candidate_paths(np.asarray(t["anchor"]),np.asarray(t[k["correct"]])))
            selected = row["given_tip_choices"].split("/")[1]
            cx,cy = t["center"]
            size = t["radius"] + 9
            panels[0].set_ylabel(k["animal"].split("_",1)[1].title()+" / "+k["view"].replace("_"," "))
            for ax in panels:
                ax.imshow(images[row["id"]], cmap="gray",vmin=0,vmax=255,interpolation="nearest")
                ax.set(xlim=(cx-size,cx+size),ylim=(cy+size,cy-size),xticks=[],yticks=[])
            for ax,path,color in zip(panels,(paths["cubic"],paths[selected],np.asarray(k["arc"])),
                                     ("#176aab","#ae4c00","#ad2674")):
                ax.plot(*path.T,color=color,lw=2)
            panels[0].set_xlabel("Pass" if row["cubic"]=="1" else "Miss")
            panels[1].set_xlabel("Pass" if row["conditional_min"]=="1" else "Miss")
        for ax,title in zip(axes[0],("Fixed cubic","VSA choice at correct tip","Reference for grading")):
            ax.set_title(title,fontsize=11)
    fig.savefig(output/"shape_examples.png",dpi=145)
    plt.close(fig)
