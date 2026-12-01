# Two-tone animal outline benchmark

Open the [three-portrait comparison](../../outputs/animal_outline_benchmark_wide_dark/stripe_comparison.png) to see what happens when the wide light bands become dark on the platypus, snake and cow. The [puzzle sheet](../../outputs/animal_outline_benchmark_wide_dark/puzzles.png) shows all four views of each qualifying portrait. In the [screening sheet](../../outputs/animal_outline_benchmark_wide_dark/answers/screening.png), red marks an outline that lost contrast near an interrupted stripe. Cyan rings mark places where a background stripe edge is visible outside the cutout and disappears inside it.

The [stimulus directory](../../outputs/animal_outline_benchmark_wide_dark/stimuli/) contains anonymous 128 × 128 images. Each pixel has intensity 64 or 192. The [answer directory](../../outputs/animal_outline_benchmark_wide_dark/answers/) holds the cutout silhouettes, locations that blend into dark bands, file key and screening measurements. All views of a portrait retain its original assignment. Six portraits are for development, the cow and dog are for checking, and three others are in reserve. The bullfrog newly qualified. An earlier edition used shifted stripes. Anonymous image numbers are specific to each edition.

## How a set qualifies

1. Prepare the original cutout with the same resize and placement as the existing animal-face generator. Use its original gray levels inside the face and blend the edges according to opacity. Round the composite to 8-bit grayscale and apply one fixed cutoff at 128. Everything below 128 becomes 64, and everything from 128 upward becomes 192.
2. Take the largest outer outline at 50% opacity as the reference for screening. Walk the neighboring boundary pixels in order. At a missing boundary pixel, the entire 3 × 3 puzzle patch must have the same tone, and the pre-quantization center pixel must differ from at least one adjacent exterior pixel by at least eight gray levels.
3. Use the known background and silhouette **only for screening**. Along the stripe direction, sample at 3, 5 and 7 pixels on both sides of a possible interruption. Outside the silhouette, the expected and observed stripe edges must both be present at all three distances. Inside, the stripe edge must be expected in the background alone and absent from the displayed image at all three distances. Allow one pixel of edge-location tolerance.
4. Require a run of at least six consecutive missing boundary pixels, with at least one point in the run within ten boundary steps of a detected interruption. Require at least two interruption locations at least eight pixels apart in the image. These are stimulus-selection thresholds. People can potentially use the stripe endpoints, the surviving outline, or internal features to infer the shape.
5. Require **all three striped views** to qualify in the same attempt. The plain view is a control. In the wide-dark view, replace each original background intensity B with 255 − B before blending in the same portrait. The rotated view turns the original stripes by 90 degrees. Start with each portrait's previously accepted settings, or the published pelican settings for the previously excluded bullfrog. Cycle through the four predefined settings at most once per portrait. The dog required denser stripes in this edition.

The [file key and selected settings](../../outputs/animal_outline_benchmark_wide_dark/answers/manifest.csv) identify each accepted view. The [screening measurements](../../outputs/animal_outline_benchmark_wide_dark/answers/screening.csv) include every striped attempt. Background settings describe the field before inversion. Angle is in degrees, phase in cycles, and half-period in fractions of image width. A dark lost sample passes the contrast-loss test in step 2 and is dark in both the puzzle and the underlying background. Divide this count by the number of outline samples to measure the fraction of the complete outline lost in dark bands. It includes stretches far from stripe ends.

## How the existing pixel VSA scores supplied repairs

The [paired scores](../../outputs/animal_outline_benchmark_wide_dark/answers/vsa_repair_scores.csv) cover the three requested portraits, including a fixed comparison on the check-set cow. For each run of at least six consecutive outline samples lost into the wide dark bands, take its middle six pixels. Use the same six positions in the original stripe condition. Construct a partial outline from true boundary pixels that have a visible edge within their 3 × 3 neighborhood. Clear the selected six pixels in both views. One candidate restores them. The other adds the same six-pixel stroke displaced by four pixels, entirely off the true outline. Eligibility uses the silhouette and geometry. These are supplied example drawings for evaluating the score.

Use the existing PixelVSA to encode the difference between each candidate drawing and the complete reference outline. A positive advantage means the correct drawing has a smaller squared error in the vector representation. Each candidate pair has the same number of drawn pixels. Its ordinary squared pixel error favors the correct drawing by exactly 12. The two backgrounds affect which other reference fragments are present in the partial drawing. The scorer sees outline drawings in both conditions. It has no direct input identifying a dark band.

Across 11 platypus, 13 cow and 7 snake locations, the correct repair ranked first in both views for each of eight random vector assignments (seeds 0 through 7, 512 dimensions). For every portrait, the direction of the *average change in the advantage* reversed across seeds. The test measures scoring sensitivity on these supplied repairs. Independent recovery from a puzzle requires a model that proposes repairs.

## Reproduce

From the project root, run the following command with the project's NumPy, SciPy, Pillow and OpenCV environment. Supply a fresh output directory for a second copy.

```powershell
python -m computationalExperiments.recovery_from_grayscale_quantization.make_outline_benchmark --output outputs/animal_outline_benchmark_repeat
python -m computationalExperiments.recovery_from_grayscale_quantization.score_dark_contour_repairs --benchmark outputs/animal_outline_benchmark_repeat
```
