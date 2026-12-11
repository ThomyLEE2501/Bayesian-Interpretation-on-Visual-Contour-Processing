"""Show matched vector decisions after the natural-gap predictions have been graded."""
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.integrate import trapezoid

from .continuous_arc import ArcComparison, SLOT_POSITIONS, spline_features
from .edge_chain_choices import read_jsonl
from .make_outline_benchmark import ROOT
from .matched_chain_scores import local_match_windows
from .pre_step5_shapes import halves
from .score_local_curves import read_rows
from .tangent_comparison import trial_trace_options


MODES = ("eight_intervals", "integrated", "random_position")
HEADINGS = ("Eight intervals", "Multiply, then integrate", "Random position per dimension")
INK, JOIN, REFERENCE = "#193449", "#006bb6", "#ffd75c"


def draw_crop(ax, image, tips, bounds, arc, candidate, grade):
    x, y, size = bounds
    ax.imshow(image, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax.set(xlim=(x, x + size), ylim=(y + size, y), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    ax.plot(*np.asarray(candidate["path"]).T, color=JOIN, lw=3,
            path_effects=[effects.withStroke(linewidth=5, foreground="white")])
    ax.plot(*arc.T, color=REFERENCE, lw=1.55, dashes=(3, 2.5),
            path_effects=[effects.withStroke(linewidth=2.7, foreground="#573a05")])
    for label, point in zip(("Start", "A", "B"), tips):
        ax.plot(*point, "o", color=INK, mec="white", ms=5.5)
        offset = np.sign(point - tips.mean(axis=0)) * (7, -9)
        align = "left" if offset[0] >= 0 else "right"
        if label == "Start":
            offset[0] = 0
            align = "center"
        ax.annotate(label, point, xytext=offset, textcoords="offset points", va="center",
                    ha=align, color=INK, weight="bold", size=10,
                    path_effects=[effects.withStroke(linewidth=2.6, foreground="white")])

    status = "Wrong tip" if grade["correct_tip"] == "0" else "Wrong bend"
    passed = grade["joint_pass"] == "1"
    shape = candidate["shape"]
    if shape.startswith("bow_"):
        shape = f"{float(shape[4:]):+.0%} bow"
    ax.set_xlabel(f"Tip {candidate['destination']}  ·  {shape}  ·  {'Pass' if passed else status}",
                  size=10.5, weight="bold", color="#006853" if passed else "#a23c17", labelpad=7)


def plot_examples(source, output):
    """Plot selected changes with the same crop and codebook across each row."""
    # Selected after grading to show a corrected tip, a missed bend, and a missed tip.
    examples = (("natural_025", 0), ("natural_019", 5))
    trials = {t["id"]: t for t in read_jsonl(source / "trials.jsonl")}
    keys = {k["id"]: k for k in read_jsonl(source / "answers.jsonl")}
    records = {(p["id"], p["mode"]): p for p in read_jsonl(output / "predictions.jsonl")}
    grades = {(r["id"], r["mode"], r["scorer"]): r for r in read_rows(output / "graded_trials.csv")}
    if any(trial_id not in trials for trial_id, _ in examples):
        return

    height = 4.25 * len(examples) + 1.15
    fig, axes = plt.subplots(len(examples), 3, figsize=(11, height), squeeze=False)
    fig.subplots_adjust(left=.035, right=.965, top=1 - 1.67 / height, bottom=.43 / height,
                        wspace=.085, hspace=.35)
    fig.text(.035, 1 - .35 / height, "How the chosen join changed", size=19, color=INK, weight="bold")
    fig.legend([Line2D([], [], color=JOIN, lw=3), Line2D([], [], color="#936700", lw=2, ls="--")],
               ["Selected join", "Reference for grading"], loc="upper right", ncol=2,
               bbox_to_anchor=(.974, 1 - .055 / height), frameon=False, labelcolor=INK, fontsize=11)
    for ax, heading in zip(axes[0], HEADINGS):
        fig.text(ax.get_position().x0 + ax.get_position().width / 2, 1 - .84 / height,
                 heading, color=INK, weight="bold", size=11.75, ha="center")

    with np.load(source / "images.npz") as images:
        for panels, (trial_id, seed) in zip(axes, examples):
            trial, key, image = trials[trial_id], keys[trial_id], images[trial_id]
            arc = np.asarray(key["arc"])
            tips = np.array([trial[name][0] for name in ("anchor", "A", "B")])
            rows = [grades[trial_id, mode, f"vsa_{seed}"] for mode in MODES]
            choices = [records[trial_id, mode]["candidates"][int(row["joint_winners"])]
                       for mode, row in zip(MODES, rows)]
            xy = np.vstack([tips, arc, *(c["path"] for c in choices)])
            size = max(23, int(np.ceil(np.ptp(xy, axis=0).max() * 1.38)) + 4)
            x, y = np.clip(((xy.min(0) + xy.max(0) - size) / 2).round(), 0,
                           np.array(image.shape[::-1]) - size) - .5
            for ax, candidate, grade in zip(panels, choices, rows):
                draw_crop(ax, image, tips, (x, y, size), arc, candidate, grade)
            animal = key["animal"].split("_", 1)[1].title()
            heading = f"{animal}   ·   Gap {trial_id[-3:]}   ·   Codebook {seed}   ·   Correct tip {key['correct']}"
            fig.text(panels[0].get_position().x0, panels[0].get_position().y1 + .12 / height,
                     heading, size=11.5, color=INK, weight="bold")

    fig.savefig(output / "choice_examples.png", dpi=165)
    plt.close(fig)


def plot_spline_comparison(source, output):
    """Show where seven sampled similarities miss a peak on the same fitted curves."""
    trial_id = "natural_016"
    trial = next(r for r in read_jsonl(source / "trials.jsonl") if r["id"] == trial_id)
    key = next(r for r in read_jsonl(source / "answers.jsonl") if r["id"] == trial_id)
    records = {r["mode"]: r for r in read_jsonl(output / "predictions.jsonl") if r["id"] == trial_id}
    grades = {r["mode"]: r for r in read_rows(output / "graded_trials.csv")
              if r["id"] == trial_id and r["scorer"] == "direct"}
    with np.load(source / "images.npz") as images:
        image = images[trial_id]
    model = ArcComparison()
    _, _, traces = trial_trace_options(trial, image, model)
    tips = np.array([trial[name][0] for name in ("anchor", "A", "B")])
    grid = model.grid
    indices = np.searchsorted(grid, SLOT_POSITIONS)
    np.testing.assert_allclose(grid[indices], SLOT_POSITIONS)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.9), width_ratios=[1, 2.65])
    fig.subplots_adjust(left=.045, right=.968, top=.81, bottom=.115, wspace=.22, hspace=.56)
    fig.text(.045, .937, "Capybara gap 016   ·   Two bends to tip B", color=INK, size=18, weight="bold")
    fig.legend([Line2D([], [], color=JOIN, lw=3), Line2D([], [], color="#936700", lw=2, ls="--"),
                Line2D([], [], color="#a23c17", marker="o", ls="none"),
                Line2D([], [], color="#06796c", lw=2)],
               ["Proposed join", "Reference for grading", "Seven samples", "Similarity along the arc"],
               loc="upper left", bbox_to_anchor=(.035, .91), ncol=4, frameon=False, labelcolor=INK)
    for (crop, chart), mode in zip(axes, ("spline_pointwise", "integrated")):
        record = records[mode]
        index, = record["winners"]["joint"][0]
        candidate = record["candidates"][index]
        draw_crop(crop, image, tips, (22.5, 13.5, 23), np.asarray(key["arc"]), candidate, grades[mode])
        chains = (traces["anchor"][candidate["anchor_trace"]],
                  traces[candidate["destination"]][candidate["target_trace"]])
        profiles = []
        for chain, half in zip(chains, halves(np.asarray(candidate["path"]))):
            guide, proposal = local_match_windows(chain, half)
            delta = spline_features(guide, grid) - spline_features(proposal, grid)
            profiles.append(np.exp(-.5 * np.square(delta).sum(axis=1)))
        similarity = np.mean(profiles, axis=0)
        sampled = similarity[indices].mean()
        integral = trapezoid(similarity, grid)
        saved = [records[m]["candidates"][index]["bend"][0] for m in ("spline_pointwise", "integrated")]
        np.testing.assert_allclose([sampled, integral], saved, atol=1e-12)

        chart.set_title(f"Seven-sample mean   {sampled:.4f}        Integral   {integral:.4f}",
                        loc="left", size=12, weight="bold", color=INK, pad=10)
        chart.fill_between(grid, similarity, color="#cbece4")
        chart.plot(grid, similarity, color="#06796c", lw=1.9)
        chart.scatter(SLOT_POSITIONS, similarity[indices], color="#a23c17", edgecolor="white", s=54, zorder=3)
        chart.set(xlim=(0, 1), ylim=(-.03, .53), yticks=[0, .25, .5], ylabel="Bend similarity")
        chart.set_xticks(np.arange(9) / 8, ["0", "⅛", "¼", "⅜", "½", "⅝", "¾", "⅞", "1"])
        chart.set_axisbelow(True)
        chart.grid(axis="x", color="#d8e1e5", lw=.9)
        chart.spines[:].set_visible(False)
        chart.tick_params(length=0, colors=INK)
    axes[1, 1].set_xlabel("Fraction of the comparison window from each tip", color=INK, labelpad=7)
    fig.savefig(output / "spline_slots.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    source = ROOT / "outputs/step6_plain_natural"
    output = ROOT / "outputs/continuous_arc"
    plot_examples(source, output)
    plot_spline_comparison(source, output)
