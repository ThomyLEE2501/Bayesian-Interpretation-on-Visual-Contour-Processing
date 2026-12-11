"""Run the finite, one-gap benchmarks specified in pre_step5_plan.json."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .edge_chain_choices import bridge, direction, read_jsonl, walk, write_jsonl
from .make_outline_benchmark import ROOT, write_csv
from .matched_chain_scores import MatchedScores, SCORERS, choose, exterior_join, local_match, route_evidence
from .pre_step5_binding import known_factors, summarize_transfer, transfer_public_scores
from .pre_step5_shapes import check_cubic_replay, grade_shapes, plot_shape_choices, predict_shapes
from .score_local_curves import read_rows
from .second_break_controls import make_pair, marked_trial, rotate, thin_stroke_runs


# Detached-stroke direction and vector-length controls.
def make_direction_controls(output):
    rng = np.random.default_rng(928)
    records = []
    for radius, offset in ((12, 4), (18, 7)):
        for turns in range(4):
            for height in (3, 5):
                swap = (turns + (radius == 18) + (height == 5)) % 2
                endpoints = rotate([(58, 18), (76, 18)], turns)
                scenes = make_pair(radius, offset, turns, 2, swap, remote_offset=2)
                pair = f"r{radius}_rot{turns}_height{height}"
                for index, sign in enumerate((1, -1)):
                    public, original, base = scenes[2 * index + 1]
                    # The constructed source extends the last slope toward the branch at y=18+2*sign.
                    x = np.arange(58, 77)
                    y = 18 - sign * np.rint(height * np.sin(np.pi * (x-58) / 18)).astype(int)
                    stroke = rotate(np.column_stack((x, y)), turns)
                    image = base.copy()
                    cv2.polylines(image, [stroke], False, 64, 1)
                    truth = dict(pair=pair, correct=original["correct"], ends=endpoints.tolist(),
                                 target_tip=rotate([(80, 18 + 2*sign)], turns)[0].tolist())
                    for condition, raster in (("present", image), ("erased", base)):
                        records.append((public, dict(truth, condition=condition), raster))
    trials, keys, images = [], [], {}
    for number, index in enumerate(rng.permutation(len(records))):
        public, key, image = records[index]
        trial_id = f"direction_{number:03d}"
        trials.append(dict(id=trial_id, **public))
        keys.append(dict(id=trial_id, **key))
        images[trial_id] = image
    write_jsonl(output/"direction_trials.jsonl", trials)
    write_jsonl(output/"direction_answers.jsonl", keys)
    np.savez_compressed(output/"direction_images.npz", **images)


def check_direction_inputs(output):
    public = {r["id"]:r for r in read_jsonl(output/"direction_trials.jsonl")}
    pairs = defaultdict(dict)
    for k in read_jsonl(output/"direction_answers.jsonl"):
        pairs[k["pair"]][k["condition"], k["correct"]] = k
    rows = []
    with np.load(output/"direction_images.npz") as images:
        for pair, group in pairs.items():
            chains, fragments, reach = [], [], []
            for (condition, label), k in group.items():
                image, t = images[k["id"]], public[k["id"]]
                runs = thin_stroke_runs(image, t["center"], t["radius"])
                marked = marked_trial(t, runs)
                chains.append([marked[c] for c in ("anchor", "A", "B")])
                ends = np.array(k["ends"])
                relays = [p for run in runs for p in (run,run[::-1]) if np.array_equal(p[[0,-1]], ends)]
                if len(relays) != int(condition == "present") or not np.array_equal(marked[label][-1], k["target_tip"]):
                    raise ValueError("Remote ink or marked source branch disagrees with construction")
                reach.append([np.linalg.norm(marked[c][-1] - ends[-1]) for c in "AB"])
                if condition == "present":
                    fragments.append(relays[0])
            if len(group) != 4 or not all(np.array_equal(a,b) for cs in chains for a,b in zip(cs,chains[0])):
                raise ValueError("Local chains or options changed across matched worlds")
            if not np.allclose(reach, np.sqrt(20)) or np.array_equal(fragments[0],fragments[1]):
                raise ValueError("Expected two distinct paths with equally reachable destinations")
            def raster(cond, label):
                return images[group[cond,label]["id"]]
            if not np.array_equal(raster("erased","A"), raster("erased","B")):
                raise ValueError("Erased worlds must be identical")
            y, x = np.nonzero(raster("present","A") != raster("present","B"))
            distance = np.linalg.norm(np.column_stack((x,y)) - t["center"], axis=1).min()
            if distance <= 29:
                raise ValueError("Changed pixels overlap the local decision area")
            rows.append(dict(pair=pair, nearest_changed_pixel=distance, changed_pixels=len(x),
                             equal_distance_to_targets=reach[0][0], identical_remote_endpoints=True,
                             identical_local_chains=True, identical_erased_worlds=True))
    write_csv(output/"direction_checks.csv", rows)
    return len(rows)


def distant_heading(anchor, target, runs, center, radius, scores):
    support = np.zeros(len(SCORERS))
    scale = 2 * np.sin(np.deg2rad(25) / 2)
    for run in runs:
        for relay in (run, run[::-1]):
            if not (exterior_join(anchor[-1], relay[0], center, radius)
                    and exterior_join(relay[-1], target[-1], center, radius)):
                continue
            if any(np.array_equal(relay, arm) or np.array_equal(relay[::-1], arm) for arm in (anchor, target)):
                continue
            outgoing = direction(relay[-1] - walk(relay[::-1], [5])[0])
            toward = direction(target[-1] - relay[-1])
            support = np.maximum(support, scores.positions((outgoing-toward)/scale))
    return support


def predict_controls(trials_file, images_file, scores, add_heading):
    rows = []
    trials = read_jsonl(trials_file)
    with np.load(images_file) as images:
        for t in trials:
            image = images[t["id"]]
            center, radius = np.array(t["center"]), t["radius"]
            runs = thin_stroke_runs(image, center, radius)
            marked = marked_trial(t, runs)
            anchor = marked["anchor"]
            options, headings = [], []
            for c in "AB":
                target = marked[c]
                path, _ = bridge(anchor, target)
                bend = (local_match(anchor, path[:13], scores, True)[0] +
                        local_match(target, path[12:][::-1], scores, True)[0]) / 2
                route, _, _ = route_evidence(anchor, target, runs, center, radius, image.shape, scores)
                span = scores.positions((anchor[0]-target[0]) / (2*radius))
                options.append(span + bend + route)
                if add_heading:
                    headings.append(distant_heading(anchor, target, runs, center, radius, scores))
            variants = {"step4": np.array(options)/3}
            if add_heading:
                variants["with_direction"] = (np.array(options) + headings)/4
            for rule, (a,b) in variants.items():
                for j, name in enumerate(SCORERS):
                    rows.append(dict(id=t["id"], scorer=name, rule=rule, score_A=a[j], score_B=b[j],
                                     choice=choose(a[j], b[j])))
    return rows


def pair_summary(predictions, keys):
    answers = {k["id"]: k for k in keys}
    groups = defaultdict(lambda: defaultdict(list))
    for r in predictions:
        k = answers[r["id"]]
        group = (r["dim"], r["scorer"], r["rule"], k["condition"], k.get("separation", 0))
        groups[group][k["pair"]].append((r, k))
    rows = []
    for (dim, scorer, rule, condition, gap), pairs in sorted(groups.items()):
        both = switches = 0
        for worlds in pairs.values():
            if len(worlds) != 2 or {k["correct"] for _,k in worlds} != {"A","B"}:
                raise ValueError("Each pair must contain exactly two opposite source groupings")
            both += all(r["choice"] == k["correct"] for r,k in worlds)
            switches += {r["choice"] for r,_ in worlds} == {"A","B"}
            if rule == "step4" and gap == 0:
                if any(abs(worlds[0][0][c] - worlds[1][0][c]) > 1e-10 for c in ("score_A","score_B")):
                    raise ValueError("Moving only the interior of the stroke changed endpoint-only scores")
        rows.append(dict(dim=dim, scorer=scorer, rule=rule, condition=condition, separation=gap,
                         pairs=len(pairs), both_correct=both, switched=switches))
    return rows


def run_controls(source, output):
    make_direction_controls(output)
    scores = MatchedScores()
    direction_rows = predict_controls(output/"direction_trials.jsonl", output/"direction_images.npz", scores, True)
    for r in direction_rows:
        r["dim"] = 512
    write_csv(output/"direction_predictions.csv", direction_rows)
    pair_count = check_direction_inputs(output)
    directions = pair_summary(direction_rows, read_jsonl(output/"direction_answers.jsonl"))
    write_csv(output/"direction_summary.csv", directions)
    # Verify the frozen 512-component implementation against the original trial-level decisions.
    historical = {(r["id"],r["scorer"]):r["choice"] for r in read_rows(source/"predictions.csv")
                  if r["extractor"] == "stroke_tips"}
    widths = []
    for dim in (512, 2048):
        model = scores if dim == 512 else MatchedScores(dim)
        rows = predict_controls(source/"trials.jsonl", source/"images.npz", model, False)
        for r in rows:
            r["dim"] = dim
            if dim == 512 and r["choice"] != historical[r["id"],r["scorer"]]:
                raise ValueError("512-component replay disagrees with the historical choice")
        widths.extend(rows)
    write_csv(output/"width_predictions.csv", widths)
    width = pair_summary(widths, read_jsonl(source/"answers.jsonl"))
    write_csv(output/"width_summary.csv", width)
    return pair_count, directions, width


def plot_direction(output):
    keys = read_jsonl(output/"direction_answers.jsonl")
    trials = {t["id"]: t for t in read_jsonl(output/"direction_trials.jsonl")}
    pair = "r12_rot0_height5"
    fig, axes = plt.subplots(2,3,figsize=(8.2,4.7),height_ratios=(2.2,1),layout="constrained")
    with np.load(output/"direction_images.npz") as images:
        for i,(condition, label) in enumerate((("present","A"), ("present","B"), ("erased","A"))):
            k = next(k for k in keys if (k["pair"], k["condition"], k["correct"]) == (pair,condition,label))
            for ax in axes[:,i]:
                ax.imshow(images[k["id"]],cmap="gray",vmin=0,vmax=255,interpolation="nearest")
                ax.set(xticks=[],yticks=[])
            axes[0,i].add_patch(plt.Rectangle((53,9),32,18,fill=False,edgecolor="#008878"))
            for tip,label in zip(trials[k["id"]]["tips"], ("Start","A","B")):
                offset = (-23,5) if label == "Start" else (3,5 if tip[1]<64 else -10)
                axes[0,i].annotate(label,tip,xytext=offset,textcoords="offset points",
                                   color="#244d70",fontsize=8,weight="bold")
            axes[0,i].set_title(f"Source follows {label}" if condition == "present" else "Distant stroke erased")
            axes[1,i].set(xlim=(53,85),ylim=(27,9))
            for x,y in k["ends"]:
                axes[1,i].scatter(x,y,s=35,facecolors="none",edgecolors="#008878",linewidth=1)
            if condition == "present":
                axes[1,i].scatter(*k["target_tip"],s=42,facecolors="none",edgecolors="#b45200",linewidth=1.5)
    axes[0,0].set_ylabel("Whole scene")
    axes[1,0].set_ylabel("Same endpoints")
    fig.savefig(output/"direction_examples.png", dpi=150)
    plt.close(fig)


def run(inputs, output):
    output.mkdir(parents=True, exist_ok=True)
    source = inputs/"edge_chain_choices"
    pairs, directions, width = run_controls(inputs/"second_break_controls",output)
    plot_direction(output)
    predict_shapes(source,output)
    # Both the original predictions and the score-to-vector transfer are frozen before grading.
    cubic_checks = check_cubic_replay(inputs/"matched_chain_scores",output)
    transfer_public_scores(output)
    transfer = summarize_transfer(output,source/"answers.jsonl")
    shapes = grade_shapes(source,output)
    plot_shape_choices(source,output)
    algebra = known_factors(output)

    def counts(rows, metric):
        return {r["scorer"]: r[metric] for r in rows}

    shape = [r for r in shapes if r["group"]=="all"]
    direct = next(r for r in shape if r["scorer"]=="direct")
    distance = []
    for dim in (512,2048):
        eligible = [r for r in width if r["dim"]==dim and r["condition"]=="present" and r["separation"]<=6]
        distance.append(dict(dim=dim, by_scorer={s:sum(r["both_correct"] for r in eligible if r["scorer"]==s)
                                                 for s in SCORERS},
                             pairs=sum(r["pairs"] for r in eligible if r["scorer"]=="direct")))
    present = [r for r in directions if r["condition"]=="present"]
    null_switches = sum(r["switched"] for r in directions + width if r["condition"]=="erased")
    out_of_reach = sum(r["switched"] for r in width if r["condition"]=="present" and r["separation"]==8)
    exact_transfer = all(r["trials"]==r["same_winners"] for r in transfer if r["method"]=="overlap_corrected")
    ready = (pairs > 0 and null_switches == 0 and out_of_reach == 0 and cubic_checks > 0 and
             all(r["recovered"]==r["known_products"] for r in algebra) and exact_transfer)
    result = dict(
        decision="ready_for_controlled_one_gap_resonator" if ready else "review_failed_controls",
        direction=dict(pairs=pairs, frozen=counts([r for r in present if r["rule"]=="step4"],"both_correct"),
                       with_heading=counts([r for r in present if r["rule"]=="with_direction"],"both_correct"),
                       erased_switches_across_width_and_direction=null_switches),
        distance=dict(eligible=distance, beyond_six_pixel_gate_switches=out_of_reach),
        portraits=dict(trials=direct["trials"], any_shape_passes=direct["any_shape"], cubic_passes=direct["cubic"],
                       given_correct_tip=counts(shape,"conditional_min"), joint_tip_correct=counts(shape,"destination_min"),
                       joint_tip_and_shape_pass=counts(shape,"joint_min"), ties=counts(shape,"joint_ties"),
                       historical_cubic_scores_reproduced=cubic_checks),
        known_bound_observations=dict(recovered=sum(r["recovered"] for r in algebra),
                                     products=sum(r["known_products"] for r in algebra),
                                     both_tied_at_top=sum(r["both_tied_at_top"] for r in algebra),
                                     equal_mixtures=sum(r["equal_mixtures"] for r in algebra)),
        score_transfer=dict(exact_all_trials_and_seeds=exact_transfer,
                            portraits=[r for r in transfer if r["group"]=="portraits"],
                            largest_corrected_error=max(r["max_score_error"] for r in transfer
                                                        if r["method"]=="overlap_corrected")),
        step5_entry="First recover known products and record ambiguous ties. Then feed the saved one-gap vectors to the resonator. Compare its destination and bend with exhaustive decoding before grading the contour.",
        interpretation="The saved observation is built from a fully enumerated score table. Recovering its best choice tests search. Discovering missing fragments, inventing a curve outside the menu, inferring a free location, deciding whether to leave a gap open and directly encoding a full scene require separate tests."
    )
    (output/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT/"outputs")
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/pre_step5")
    args = parser.parse_args()
    print(run(args.inputs,args.output)["decision"])
