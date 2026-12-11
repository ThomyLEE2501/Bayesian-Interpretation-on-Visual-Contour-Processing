"""Plot Step 6 hint, natural-gap, and visible-trace comparisons."""
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np

from .edge_chain_choices import direction, grade_path, read_jsonl, walk
from .grayscale_fields import composite
from .make_animal_face_stimuli import prepare_face
from .make_outline_benchmark import SOURCES, as_bytes
from .matched_chain_scores import SCORERS
from .pre_step5_shapes import candidate_paths


def plot_hint_examples(source, output, rows):
    # Chosen after grading for explanation only. Dictionary 2 matches the Step 5 figure.
    examples = (("trial_0164", "matching"), ("trial_0139", "misleading"), ("trial_0085", "matching"))
    tests = {t["id"]: t for t in read_jsonl(source / "trials.jsonl")}
    answers = {t["id"]: t for t in read_jsonl(source / "answers.jsonl")}
    predictions = {p["id"]: p for p in read_jsonl(output / "predictions.jsonl") if p["seed"] == 2}
    graded = {r["id"]: r for r in rows if r["seed"] == 2}
    colors = {"A": "#0c5198", "B": "#b6440b"}
    ink = "#152838"
    fig, axes = plt.subplots(3, 5, figsize=(12.8, 8.9))
    fig.subplots_adjust(left=.054, right=.985, top=.85, bottom=.075, hspace=.38, wspace=.115)
    fig.text(.05, .947, "Can a later hint change the chosen contour?", color=ink, size=20, weight="bold")
    fig.text(.05, .906, "The simulated hint favors a horizontal or vertical join. Each endpoint keeps its own bend.",
             color="#415669", size=12)
    for ax, title in zip(axes[0], ("Marked gap", "Both retained paths", "Before hint", "After hint", "Reference")):
        ax.set_title(title, size=12, color=ink, pad=10, weight="bold")
    outline = [effects.Stroke(linewidth=4.5, foreground="white"), effects.Normal()]
    with np.load(source / "images.npz") as images:
        for panels, (i, condition) in zip(axes, examples):
            t, k, p, r = tests[i], answers[i], predictions[i], graded[i]
            image = images[i]
            extent = 2 * (t["radius"] + 7)
            x, y = np.clip(np.array(t["center"]) - extent / 2, 0, np.array(image.shape[::-1]) - extent) - .5
            paths = {tip + "/" + shape: path for tip in "AB"
                     for shape, path in candidate_paths(np.array(t["anchor"]), np.array(t[tip]))}
            for j, ax in enumerate(panels):
                ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                ax.spines[:].set_visible(False)
                if j:
                    ax.set(xlim=(x, x + extent), ylim=(y + extent, y))
            panels[0].add_patch(plt.Rectangle((x, y), extent, extent, fill=False, ec="#007665", lw=2))
            panels[0].set_ylabel(k["animal"].split("_")[1].title(), size=12, weight="bold", color=ink)
            panels[0].set_xlabel(k["view"].replace("_", " ").title() + "  /  " + i[-4:], color=ink)
            for name in p["retained"]:
                panels[1].plot(*paths[name].T, color=colors[name[0]], lw=2.6, path_effects=outline)
            for label, offset in (("A", .28), ("B", .72)):
                panels[1].text(offset, -.10, "Tip " + label, ha="center", transform=panels[1].transAxes,
                               color=colors[label], weight="bold", fontsize=10)
            horizontal = (r["reference_axis"] == 1) == (condition == "matching")
            cue = "horizontal" if horizontal else "vertical"
            for ax, field, hint in ((panels[2], "combined", "none"), (panels[3], condition, cue)):
                name = r[field]
                ax.plot(*paths[name].T, color=colors[name[0]], lw=2.6, path_effects=outline)
                b = p["support_B"][hint]
                support = b if name[0] == "B" else 1 - b
                status = "pass" if r[field + "_pass"] else "miss"
                ax.set_xlabel(f"{name[0]}  ·  {support:.1%} support  ·  {status}", color=colors[name[0]])
            panels[3].text(.5, .93, cue.capitalize() + " hint", ha="center", va="center", size=9.5,
                           transform=panels[3].transAxes, color=ink, bbox=dict(fc="white", ec="none", pad=2))
            panels[4].plot(*np.array(k["arc"]).T, color="#006656", lw=2.5, path_effects=outline)
            panels[4].set_xlabel(f"Tip {k['correct']}  ·  {condition} hint", color="#006656")
    fig.text(.05, .015, "Dictionary 2   /   Selected development examples. Percentages show the model’s support for the chosen endpoint.",
             size=10, color="#415669")
    fig.savefig(output / "hint_examples.png", dpi=135)
    plt.close(fig)


def before_quantization(key, image):
    face, alpha = np.asarray(prepare_face(SOURCES / (key["animal"] + ".png"))).transpose(2, 0, 1)
    gray = as_bytes(composite(np.full_like(face, key["background"]), face, alpha / 255.))
    if not np.array_equal(image, np.where(gray >= key["cutoff"], 192, 64)):
        raise ValueError("Example is not the original unmasked quantization")
    return gray


def plot_plain_examples(output, rows):
    trials = {t["id"]: t for t in read_jsonl(output / "trials.jsonl")}
    keys = {k["id"]: k for k in read_jsonl(output / "answers.jsonl")}
    scored = {r["id"]: r for r in rows if r["seed"] == 2}
    examples = ("natural_019", "natural_006", "natural_010")
    ink = "#1a3043"
    palette = {"A": "#0959b0", "B": "#ba4600"}
    fig, axes = plt.subplots(3, 5, figsize=(13.6, 9.6))
    fig.subplots_adjust(left=.058, right=.982, top=.85, bottom=.085, hspace=.36, wspace=.11)
    fig.text(.052, .945, "When the outline disappears into a plain background",
             color=ink, weight="bold", size=19)
    fig.text(.052, .903, "Only quantization removes contrast. The square marks the crop shown at right.",
             color="#465e6e", size=12)
    for ax, label in zip(axes[0], ("Two-tone portrait", "Before quantization", "Both retained paths",
                                     "Learned choice", "Reference outline")):
        ax.set_title(label, color=ink, weight="bold", size=11.5, pad=10)
    stroke = [effects.Stroke(linewidth=4.2, foreground="white"), effects.Normal()]
    with np.load(output / "images.npz") as images:
        for panels, i in zip(axes, examples):
            t, k, r = trials[i], keys[i], scored[i]
            image = images[i]
            pre = before_quantization(k, image)
            paths = {tip + "/" + name: path for tip in "AB"
                     for name, path in candidate_paths(np.array(t["anchor"]), np.array(t[tip]))}
            arc = np.asarray(k["arc"])
            retained = r["retained"].split("|")
            xy = np.vstack([arc] + [paths[n] for n in retained])
            size = max(30, int(np.ceil(np.ptp(xy, axis=0).max())) + 12)
            x, y = np.clip(((xy.min(0) + xy.max(0) - size) / 2).round(), 0,
                           np.array(image.shape[::-1]) - size) - .5
            for j, ax in enumerate(panels):
                ax.imshow(pre if j == 1 else image, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
                ax.set(xticks=[], yticks=[])
                ax.spines[:].set_visible(False)
                if j:
                    ax.set(xlim=(x, x+size), ylim=(y+size, y))
            panels[0].add_patch(plt.Rectangle((x, y), size, size, fill=False, ec="#0a8372", lw=2.1))
            panels[0].set_ylabel(k["animal"].split("_")[1].title(), size=12, weight="bold", color=ink)
            panels[0].set_xlabel(f"Gap {i[-3:]}  /  cutoff {k['cutoff']}", color=ink)
            panels[1].set_xlabel(f"Background level {k['background']}", color=ink)
            for n in retained:
                panels[2].plot(*paths[n].T, lw=2.4, color=palette[n[0]], path_effects=stroke)
            for tip, xpos in (("A", .28), ("B", .72)):
                panels[2].text(xpos, -.10, "Tip " + tip, weight="bold", color=palette[tip], ha="center",
                               transform=panels[2].transAxes)
            n = r["combined"]
            panels[3].plot(*paths[n].T, lw=2.4, color=palette[n[0]], path_effects=stroke)
            label = "Pass" if r["combined_pass"] else ("Wrong tip" if not r["combined_tip"] else "Wrong bend")
            panels[3].set_xlabel(f"Tip {n[0]}  ·  {label}", color=palette[n[0]], weight="bold")
            panels[4].plot(*arc.T, lw=2.4, color="#026556", path_effects=stroke)
            panels[4].set_xlabel(f"Tip {k['correct']}  ·  {k['flat']} hidden samples", color="#026556")
    fig.text(.052, .022, "Dictionary 2   /   Selected examples. The model receives three visible chain segments. The reference marks the arc used for grading.",
             color="#465e6e", size=10)
    fig.savefig(output / "examples.png", dpi=120)
    plt.close(fig)


def plot_tangent_comparison(source, output):
    """Regenerate the capybara panel from the saved decisions for dictionary 2."""
    trial_id = "natural_010"
    key = next((k for k in read_jsonl(source / "answers.jsonl")
                if k["id"] == trial_id and k["animal"] == "05_capybara"), None)
    if key is None:
        return
    records = {r["mode"]: r for r in read_jsonl(output / "predictions.jsonl") if r["id"] == trial_id}
    decisions = []
    for mode in ("supplied", "all_visible"):
        record = records[mode]
        indices = record["winners"]["joint"][SCORERS.index("vsa_2")]
        decisions.append([(record["candidates"][i], record["traces"]) for i in indices])
    with np.load(source / "images.npz") as images:
        image = images[trial_id]
    gray = before_quantization(key, image)
    arc = np.asarray(key["arc"])
    paths = [np.asarray(candidate["path"]) for choices in decisions for candidate, _ in choices]
    xy = np.vstack([arc, *paths])
    size = max(30, int(np.ceil(np.ptp(xy, axis=0).max())) + 12)
    x, y = np.clip(((xy.min(0) + xy.max(0) - size) / 2).round(), 0,
                   np.array(image.shape[::-1]) - size) - .5
    ink, blue, orange, green = "#1a3043", "#0959b0", "#ba4600", "#026556"
    fig, panels = plt.subplots(1, 5, figsize=(14.6, 4.1))
    fig.subplots_adjust(left=.035, right=.978, top=.77, bottom=.22, wspace=.14)
    fig.text(.035, .925, "Capybara forehead with alternative edge directions", size=19, color=ink,
             weight="bold")
    headings = ("Two-tone portrait", "Before quantization", "One trace per tip", "All traces per tip",
                "Reference outline")
    for index, (ax, title) in enumerate(zip(panels, headings)):
        ax.imshow(gray if index == 1 else image, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.set_title(title, color=ink, size=12, weight="bold", pad=10)
        if index:
            ax.set(xlim=(x, x+size), ylim=(y+size, y))
    panels[0].add_patch(plt.Rectangle((x, y), size, size, fill=False, ec=green, lw=2.2))
    panels[0].set_xlabel(f"Gap {trial_id[-3:]}  /  cutoff {key['cutoff']}", color=ink)
    panels[1].set_xlabel(f"Background level {key['background']}", color=ink)
    stroke = [effects.Stroke(linewidth=4.2, foreground="white"), effects.Normal()]
    for ax, choices in zip(panels[2:4], decisions):
        errors = []
        passes = []
        for candidate, traces in choices:
            path = np.asarray(candidate["path"])
            error, good = grade_path(path, arc)
            errors.append(error)
            passes.append(good and candidate["destination"] == key["correct"])
            color = blue if candidate["destination"] == "A" else orange
            ax.plot(*path.T, lw=2.4, color=color, path_effects=stroke)
            for label, index in (("anchor", candidate["anchor_trace"]),
                                 (candidate["destination"], candidate["target_trace"])):
                chain = np.asarray(traces[label][index])
                tip = chain[0]
                tangent = direction(tip - walk(chain, [5])[0])
                ax.annotate("", xy=tip + 5*tangent, xytext=tip,
                            arrowprops=dict(arrowstyle="->", color=orange, lw=1.35,
                                            shrinkA=0, shrinkB=0))
        distance = f"{errors[0]:.2f}" if len(errors) == 1 else f"{min(errors):.2f}–{max(errors):.2f}"
        verdict = "Pass" if all(passes) else "Fails path test"
        ax.set_xlabel(f"{distance} px mean distance\n{verdict}", color=ink, size=10)
    panels[4].plot(*arc.T, lw=2.4, color=green, path_effects=stroke)
    panels[4].set_xlabel(f"{key['flat']} hidden outline samples", color=green)
    fig.text(.035, .058, "Dictionary 2, same endpoint locations in both conditions. "
             "Orange arrows show the directions of the chosen traces. The reference was used for grading.",
             color="#465e6e", size=10.5)
    fig.savefig(output / "capybara_tangents.png", dpi=180)
    plt.close(fig)
