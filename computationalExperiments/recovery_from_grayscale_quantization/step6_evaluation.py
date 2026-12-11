"""Grade saved Step 6a decisions. No fitting or choice of a new bend occurs here."""
from collections import Counter, defaultdict
import json

from contour_models.contour_prior import axis
from .edge_chain_choices import read_jsonl
from .make_outline_benchmark import DEVELOPMENT, write_csv
from .matched_chain_scores import SEEDS
from .pre_step5_binding import NAMES
from .step5_evaluation import reference_paths
from .step5_resonator import save_json


def passed(choices, valid):
    return int(bool(choices) and set(choices) <= valid)


def baselines(inputs, ids):
    old = {(p["id"], p["seed"]): {"step5": p["winners"]}
           for p in read_jsonl(inputs / "step5_resonator" / "predictions.jsonl") if p["id"] in ids}
    for p in read_jsonl(inputs / "pre_step6" / "predictions.jsonl"):
        if p["source"] != "original" or p["id"] not in ids or p["evidence"] != "step5":
            continue
        baseline = old[p["id"], p["seed"]]
        if p["rule"] == "hard" and p["choice"] != baseline["step5"]:
            raise ValueError("Step 5 replay mismatch")
        if p["rule"] == "linked":
            baseline["exhaustive"] = p["choice"]
            baseline["frozen_pair"] = p["branches"]
        if p["rule"] == "gradual":
            baseline["gradual"] = p["choice"]
    return old


def verify_folds(models, animals, cohort=DEVELOPMENT):
    if (not set(cohort) <= set(DEVELOPMENT) or len(set(cohort)) < 2 or
            set(models) != set(cohort) or set(animals.values()) != set(cohort)):
        raise ValueError("Unexpected development animals")
    for held, model in models.items():
        test = {i for i, animal in animals.items() if animal == held}
        if (sorted(test) != sorted(model["test_ids"]) or sorted(set(animals) - test) != model["training_ids"]
                or model["training_animals"] != sorted(set(cohort) - {held})):
            raise ValueError("Training and test animals must be disjoint and exhaustive")


def grade(inputs, output):
    source = inputs / "edge_chain_choices"
    keys, passing = reference_paths(source, {t["id"] for t in read_jsonl(source / "trials.jsonl")})
    old = baselines(inputs, passing)
    return grade_predictions(keys, passing, old, output)


def grade_predictions(keys, passing, old, output, cohort=DEVELOPMENT):
    animals = {i: keys[i]["animal"] for i in passing}
    models = json.loads((output / "models.json").read_text(encoding="utf-8"))
    verify_folds(models, animals, cohort)
    pred = read_jsonl(output / "predictions.jsonl")
    if (len(pred) != len(passing) * len(SEEDS) or
            {(r["id"], r["seed"]) for r in pred} != {(i, s) for i in passing for s in SEEDS}):
        raise ValueError("Expected each portrait gap exactly once per dictionary")
    rows = []
    for p in pred:
        i, s = p["id"], p["seed"]
        k = keys[i]
        valid, baseline = passing[i], old[i, s]
        if k["animal"] != p["excluded"] or {n[0] for n in p["retained"]} != {"A", "B"}:
            raise ValueError("Incorrect prediction fold or missing endpoint branch")
        choices = dict(p["choices"])
        for mode in ("combined", "horizontal", "vertical"):
            if not set(choices[mode]) <= set(p["retained"]):
                raise ValueError("A hint changed a bend or created a new branch")
        correct_axis = axis(k["arc"][0], k["arc"][-1])
        horizontal, vertical = choices.pop("horizontal"), choices.pop("vertical")
        if correct_axis:
            choices["matching"], choices["misleading"] = (
                (horizontal, vertical) if correct_axis == 1 else (vertical, horizontal))
        # Cross the existing endpoint choice with a new bend, changing only one factor.
        original_tips = {n[0] for n in baseline["step5"]}
        choices["step5_tip_combined"] = [n for n in p["retained"] if n[0] in original_tips]
        choices["step5_tip_straight"] = [tip + "/straight" for tip in sorted(original_tips)]
        choices["step5_tip_cubic"] = [tip + "/cubic" for tip in sorted(original_tips)]
        for rule in ("step5", "gradual", "exhaustive"):
            choices[rule] = baseline[rule]
        before = choices["combined"]
        support = p["support_B"]["none"]
        record = dict(id=i, seed=s, animal=k["animal"], view=k["view"], correct=k["correct"],
                      available=int(bool(valid)), valid="|".join(sorted(valid)), p_B=support,
                      ambiguous=int(.35 <= support <= .65), distinguishes=int(set(p["axes"]) == {-1, 1}),
                      reference_axis=correct_axis, retained="|".join(p["retained"]),
                      either=int(bool(set(p["retained"]) & valid)),
                      either_fixed=int(bool(set(baseline["frozen_pair"]) & valid)))
        for rule, selected in choices.items():
            if not selected or not set(selected) <= set(NAMES):
                raise ValueError("Expected a nonempty selection of supplied paths")
            record[rule] = "|".join(selected)
            record[rule + "_tip"] = int({n[0] for n in selected} == {k["correct"]})
            record[rule + "_pass"] = passed(selected, valid)
            record[rule + "_switch"] = int({n[0] for n in selected} != {n[0] for n in before})
        rows.append(record)
    return rows


def summarize(rows):
    by_group = defaultdict(Counter)
    hint_counts = defaultdict(Counter)
    for r in rows:
        for field, ok in r.items():
            if not field.endswith("_pass"):
                continue
            rule = field[:-5]
            if rule in ("matching", "misleading"):
                stats = Counter(runs=1, switches=r[rule + "_switch"], tip=r[rule + "_tip"],
                                tip_before=r["combined_tip"], before=r["combined_pass"], passes=ok,
                                gains=int(ok and not r["combined_pass"]), losses=int(r["combined_pass"] and not ok))
                for group in ("all", "ambiguous" if r["ambiguous"] else "clearer"):
                    hint_counts[rule, group, "all"].update(stats)
                    if r["distinguishes"]:
                        hint_counts[rule, group, "different_axes"].update(stats)
                continue
            stats = Counter(runs=1, tip=r[rule + "_tip"], passes=ok, ties=int("|" in r[rule]),
                            gains=int(ok and not r["step5_pass"]), losses=int(r["step5_pass"] and not ok))
            for kind, group in (("overall", "all"), ("animal", r["animal"]), ("seed", r["seed"]),
                                ("animal_seed", f'{r["animal"]}/{r["seed"]}')):
                by_group[kind, group, rule].update(stats)
    summary = [dict(group=k, value=g, rule=r, **c) for (k, g, r), c in by_group.items()]
    hints = [dict(hint=r, confidence=g, eligibility=e, **c) for (r, g, e), c in hint_counts.items()]
    return summary, hints


def save_summary(rows, output):
    summary, hints = summarize(rows)
    write_csv(output / "graded_trials.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "hints.csv", hints)
    totals = {r["rule"]: {k: r[k] for k in ("runs", "tip", "passes", "ties", "gains", "losses")}
              for r in summary if r["group"] == "overall"}
    stages = Counter("no_supplied_pass" if not r["available"] else
                     "no_retained_pass" if not r["either"] else
                     "passed" if r["combined_pass"] else "passing_branch_not_selected" for r in rows)
    result = dict(gaps=len({r["id"] for r in rows}), dictionaries=len(SEEDS), runs=len(rows),
                  supplied_pass_exists=sum(r["available"] for r in rows),
                  frozen_pair_contains_pass=sum(r["either_fixed"] for r in rows),
                  learned_pair_contains_pass=sum(r["either"] for r in rows),
                  learned_outcomes=stages,
                  informative_gaps=len({r["id"] for r in rows if r["distinguishes"] and r["reference_axis"]}),
                  diagonal_reference_runs=sum(r["reference_axis"] == 0 for r in rows),
                  no_hint=totals, hint_control=hints)
    save_json(output / "results.json", result)
    return result


def evaluate(inputs, output):
    rows = grade(inputs, output)
    save_summary(rows, output)
    from .step6_examples import plot_hint_examples
    plot_hint_examples(inputs / "edge_chain_choices", output, rows)
