# Grayscale quantization and contour recovery

Use the [implementation branch map](../../docs/research/CONTOUR_IMPLEMENTATION_BRANCHES.md) to follow the experiments and find their saved results. The [outline benchmark](outline_benchmark.md) describes the stimuli, grading, and controls. The [notebook](recovery_from_grayscale_quantization.ipynb) introduces the grayscale simulation.

Run scripts marked **Run** from the repository root with `python -m computationalExperiments.recovery_from_grayscale_quantization.<module>`. Most list inputs and options with `--help`. Files marked **Support** supply functions used by other scripts.

| Script | Use | What it does |
| --- | --- | --- |
| [continuous_arc.py](continuous_arc.py) | Run | Compares fixed arc samples, numerical integration, and random arc positions. Also runs the quadratic candidate and quadratic guide comparisons. |
| [continuous_arc_examples.py](continuous_arc_examples.py) | Run | Plots choices from the default arc-scoring run and shows how the similarity profile differs between seven samples and integration. |
| [edge_chain_choices.py](edge_chain_choices.py) | Run | Traces visible edges, builds marked two-choice trials, and provides the cubic and quadratic join generators and path-grading helpers. |
| [grayscale_fields.py](grayscale_fields.py) | Support | Creates grayscale gradients and composites them with foreground intensity and transparency. |
| [grayscale_regions.py](grayscale_regions.py) | Support | Generates synthetic region scenes, quantizes their grayscale values, measures which boundaries survive, and encodes region evidence. |
| [leave_open.py](leave_open.py) | Run | Builds matched trials with no correct offered destination and evaluates when the scorer should leave a gap open. |
| [local_score_variants.py](local_score_variants.py) | Run | Replays tolerance for shifted bends along an arc and weighting the two end scores by their usable lengths. |
| [make_animal_face_stimuli.py](make_animal_face_stimuli.py) | Run | Prepares grayscale portraits and generates their two-tone variants under different backgrounds and quantization settings. |
| [make_outline_benchmark.py](make_outline_benchmark.py) | Run | Builds the portrait-outline benchmark, including visible images and held-out outline references for scoring recovery. |
| [match_original_face_density.py](match_original_face_density.py) | Run | Tests how a filtered two-tone portrait changes when its spatial power spectrum is matched to the original grayscale portrait or to another portrait. |
| [matched_chain_scores.py](matched_chain_scores.py) | Run | Replays direct and vector-based scoring on the same edge chains. Supplies shared proximity, reflected-guide, and curve-comparison functions. |
| [natural_scene_spectra.py](natural_scene_spectra.py) | Run | Measures image spectra for whole natural scenes and their local windows. |
| [one_over_f_backgrounds.py](one_over_f_backgrounds.py) | Run | Replays the same inverse-frequency filters on uniform backgrounds and linear brightness ramps. |
| [one_over_f_density.py](one_over_f_density.py) | Run | Tests whether favoring an image power spectrum that decreases as inverse spatial frequency helps recover missing outlines. |
| [plain_gaps.py](plain_gaps.py) | Support | Finds naturally missing outline sections on uniform backgrounds and extracts visible pixel traces for the saved natural-gap trials. |
| [pre_step5.py](pre_step5.py) | Run | Runs the candidate-shape and vector-scoring checks before Step 5, including controls with detached strokes and different vector lengths. |
| [pre_step5_binding.py](pre_step5_binding.py) | Support | Builds vector codes for endpoint–curve choices, packs candidate scores into a joint vector, and checks how the scores transfer across encodings. |
| [pre_step5_shapes.py](pre_step5_shapes.py) | Support | Builds the fixed set of straight, bowed, and cubic paths, splits them into halves for end-window scoring, and grades early shape comparisons. |
| [pre_step6.py](pre_step6.py) | Run | Checks search and scoring before Step 6, including fixed versus gradual competition and the effects of additional visible cues. |
| [run_curved_connections.py](run_curved_connections.py) | Run | Tests straight and bowed joins at stripe interruptions and supplies the geometric comparison with a reference outline. |
| [run_grouping_experiment.py](run_grouping_experiment.py) | Run | Runs the synthetic grayscale-region experiment and compares how well visible evidence identifies the intended grouping. |
| [run_stripe_interruptions.py](run_stripe_interruptions.py) | Run | Finds interruptions in striped outline images and tests straight joins using the visible boundaries and stripe pattern. |
| [score_dark_contour_repairs.py](score_dark_contour_repairs.py) | Run | Uses the pixel-based vector scorer to compare candidate repairs for missing dark contours. |
| [score_local_curves.py](score_local_curves.py) | Run | Checks whether local shape scores recognize similar bends when the curves are slightly displaced. |
| [second_break_controls.py](second_break_controls.py) | Run | Tests whether moving a detached stroke along the outer route changes a contour choice while preserving the local evidence at the tips. |
| [step5_evaluation.py](step5_evaluation.py) | Support | Grades saved Step 5 choices against reference paths and summarizes endpoint and curve recovery. |
| [step5_resonator.py](step5_resonator.py) | Run | Alternates between selecting an endpoint and a bend from their joint vector representation, then compares the choices with exhaustive search. |
| [step6_evaluation.py](step6_evaluation.py) | Support | Grades saved Step 6 predictions, verifies that training and test portraits are disjoint, and summarizes comparisons and hint effects. |
| [step6_examples.py](step6_examples.py) | Support | Plots the marked-gap hint examples, natural-gap examples, and the capybara comparison of one versus all visible traces. |
| [step6_plain.py](step6_plain.py) | Run | Prepares, scores, and grades the primary natural-gap benchmark. Also runs the older masked control and the all-traces comparison. |
| [step6_prior.py](step6_prior.py) | Run | Fits curve preferences and scoring weights with one portrait held out at a time, then scores the marked-gap trials. |
| [tangent_comparison.py](tangent_comparison.py) | Support | Compares supplied traces with all visible traces at the same tips. Shares candidate generation, ranking, and grading with other natural-gap replays. |
| [uniform_backgrounds.py](uniform_backgrounds.py) | Run | Measures missing-contour recovery on uniform fields and compares conditions matched by portrait and contrast. |

## Merged scripts and replay commands

The commands below retain the original output folders. Pass `--output <folder>` to save a separate replay.

| Former script | Current entry point |
| --- | --- |
| `guide_comparison.py` | `python -m computationalExperiments.recovery_from_grayscale_quantization.continuous_arc --compare-guides` |
| `soft_arc_position.py` | `python -m computationalExperiments.recovery_from_grayscale_quantization.local_score_variants position-tolerance` |
| `endpoint_weighted_bends.py` | `python -m computationalExperiments.recovery_from_grayscale_quantization.local_score_variants endpoint-weighting` |
| `open_gap_controls.py` | Control generation now lives in [leave_open.py](leave_open.py) and runs with the leave-open benchmark. |
| `plain_examples.py` | All Step 6 plots now live in [step6_examples.py](step6_examples.py) and run from the same grading and comparison commands. |
| `pre_step5_controls.py` | The checks now live in [pre_step5.py](pre_step5.py) and run with the pre-Step 5 benchmark. |
