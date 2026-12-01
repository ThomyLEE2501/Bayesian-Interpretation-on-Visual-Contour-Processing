# Can a scorer tell a bill contour from a stripe?

This CPU pilot compares two synthetic line drawings of the same 128 × 128 pelican against its pre-quantized grayscale composite. The intended drawing continues the upper bill outline. The alternative continues it into a visible background stripe. The score is the cosine similarity to the grayscale reference for the intended drawing minus the similarity for the alternative. Positive values indicate correct rankings. The CSV records all attempts, including those without a qualifying stripe.

## Stimuli and eligibility

The generator reuses the project's transparent portrait, periodic field, compositing function and quantizer. Background baseline is 160, bin width is 128, and bin phase is zero. The *background stripe phase* takes 16 equally spaced values in one cycle, including the published demo's phase of 0.25. Each phase is tried at four upper bill locations. The reference is regenerated from the same layers and phase as each pair.

Both drawings start with identical Canny edges from the quantized image. The generator uses the source alpha to trace two short bill fragments and erase a common gap between them. One candidate connects the bill fragments. The other connects the lower bill fragment to a background edge. The alternate endpoint must be on an observed edge outside the silhouette, have a neighboring edge pixel immediately above, lie at least five pixels beyond the rim, and be reachable in the same 18 rows. Of the eligible endpoints the generator takes the one closest to the intended stroke length. Each drawing adds exactly 17 black pixels. Stroke orientation, curvature and Euclidean length can still differ. The mask and candidate endpoints are available only to the stimulus generator. Each scorer receives individual raster images.

## Reused encoders

- **Frozen CNN.** The [SqueezeNet authors' repository](https://github.com/forresti/SqueezeNet/tree/51147dc0681638c28aad593b9e923f3500117125/SqueezeNet_v1.1) supplies the ImageNet-trained SqueezeNet 1.1 weights and network definition. OpenCV DNN runs them on a 227 × 227 resize of the full frame, repeated across three channels with BGR mean subtraction. The scorer flattens and normalizes each of three spatial activation maps (Fire 3, 5 and 9), concatenates them, and normalizes again. The classifier head is unused.
- **Contour grouping.** [OpenCV contrib's Edge Drawing implementation](https://github.com/opencv/opencv_contrib/blob/4.12.0/modules/ximgproc/src/edge_drawing.cpp) extracts ordered edge chains. Our bottom-up linker repeatedly joins compatible endpoints up to six pixels apart when both tangent directions agree with the gap direction to within 45 degrees. Each image is encoded by where point pairs occur along a chain and their orientation at separations of 4, 12 and 24 trace steps. Counts are pooled on a 16 × 16 spatial grid with eight orientations and smoothed before square-rooting and normalization. This is a geometric prototype. Learned part identities, semantic hints and top-down recurrent inference are still open.
- **Controls.** The same descriptor on unlinked chains measures performance before endpoint merging. The short-span control uses only 4-step chords on unlinked chains. The pixel control uses centered grayscale intensities.

## Reproduce

Run from the repository root with the project requirements installed. The pilot additionally uses the CPU wheel `opencv-contrib-python-headless==4.12.0.88`. The following PowerShell commands cache the upstream files and run the comparison with the active Python environment.

```powershell
python -m pip install opencv-contrib-python-headless==4.12.0.88
$modelDir = New-Item -ItemType Directory -Force .venv/pelican_cnn
$upstream = 'https://raw.githubusercontent.com/forresti/SqueezeNet/51147dc0681638c28aad593b9e923f3500117125/SqueezeNet_v1.1'
foreach ($file in 'deploy.prototxt','squeezenet_v1.1.caffemodel') {
    Invoke-WebRequest "$upstream/$file" -OutFile (Join-Path $modelDir $file)
}
$env:OPENBLAS_NUM_THREADS = '1'
python -m computationalExperiments.pelican_contour_grouping.run_pelican_pilot
```

## Observed results

27 of 64 attempted pairs met the endpoint rule, covering 10 of 16 phases. Correct rankings were 15/27 for pixels, 27/27 for SqueezeNet, 27/27 for short-span edges, 26/27 for traced chains, and 26/27 after endpoint merging. There were no ties at a tolerance of 1e-10. At the published background phase, all three edge descriptors and the CNN selected the bill connection. The linked-chain scorer's error occurred at phase 0.0625 and row 78.

The short-span control already solves these selected pairs. A harder test would match the local tangent and curvature at each junction and vary which distant structure the stroke ultimately reaches. These variants reuse one animal and are synthetic edits. Testing transfer requires independently labeled boundaries on other animals and independent reference judgments for human drawings.

[Example pairs](../../outputs/pelican_contour_grouping/pairs.png) · [Per-pair scores](../../outputs/pelican_contour_grouping/rankings.csv)

## Follow-up: same initial contour, different destination

Run `python -m computationalExperiments.pelican_contour_grouping.run_bill_tip_comparison` from the project root with the same environment and frozen weights. This test follows the upper rim to the actual distal tip of this portrait at pixel (111, 114), with (x, y) measured from the top left. The alternative terminates on an observed exterior stripe on the same row, at least five columns to the right. It must have an adjacent edge pixel in the following row. The generator tries the closest qualifying endpoint first, using geometry alone.

For every eligible scene we build **two comparisons** using the same reference, shared base drawing, correct completion and stripe endpoint. The direct alternative takes a straight raster path to the stripe. The shared-start alternative follows the exact rim for at least 13 pixels before a smooth lateral displacement begins, constrained to one pixel per row and an 8-connected path. Rounding prolongs the identical section. All three drawings add exactly the same number of black pixels to that scene's base. The generator supplies short bill flanks to the common drawing and clears the same narrow corridors for all three paths. The encoders only receive the raster images. The rightmost panel of the figure overlays both strokes for inspection.

The grid crosses four start rows, 16 background stripe phases, and baselines 160, 152 and 144. Additional baselines bring a quantized background edge within reach of the actual tip. Of 192 attempted layouts, 76 passed the construction rules (0 at baseline 160, 36 at 152, and 40 at 144). Thus the published puzzle at baseline 160 contributes no scored pair here. Across eligible cases, the shared-start paths have 17–25 identical initial pixel positions, versus 1–14 for the direct alternatives. Each variant adds 35–59 pixels depending on the start row.

| Scorer | Correct against direct alternative | Correct against shared-start alternative |
| --- | ---: | ---: |
| Centered pixels | 52/76 | 11/76 |
| SqueezeNet | 59/76 | 75/76 |
| Short-span edge descriptor | 46/76 | 22/76 |
| Traced chains | 43/76 | 43/76 |
| Chains after endpoint merging | 49/76 | 41/76 |

There were no ties. Matching the start impaired the short-span descriptor; the CNN ranked the correct drawing first in 35/36 and 40/40 shared-start cases at the two eligible baselines. Its score can exploit differences in the later curvature, endpoint neighborhood, and agreement with the registered grayscale reference. The shared-start manipulation changes the foil's downstream path as well as its prefix. These rank counts alone cannot identify a CNN mechanism or isolate sensitivity to destination. Multiple rows reuse the same geometry, and every scene uses the same portrait.

[Shared-start example drawings](../../outputs/pelican_contour_grouping/bill_tip_pairs.png) · [All attempts and paired scores](../../outputs/pelican_contour_grouping/bill_tip_rankings.csv)

### Completing the bill versus leaving the gap open

The same command also scores the incomplete base drawing on each of the same 76 eligible layouts. It serves as a synthetic proxy for an uncued drawing. It contains the common bill fragments and the cleared gap. A participant could make a different reconstruction before receiving a hint. Both completed versions add 35–59 black pixels; their initial 17–25 stroke positions agree. Each score is cosine similarity to the same grayscale reference, using the same frozen encoder.

| Scorer | Tip above incomplete | Stripe above incomplete | Tip above stripe |
| --- | ---: | ---: | ---: |
| SqueezeNet | 76/76 | 75/76 | 75/76 |
| Short local edges | 70/76 | 75/76 | 22/76 |
| Traced contours | 63/76 | 56/76 | 43/76 |
| Contours after joining gaps | 63/76 | 56/76 | 41/76 |
| Centered pixels | 0/76 | 25/76 | 11/76 |

The median CNN gain over the incomplete drawing was 0.00392 for the tip and 0.00232 for the stripe. There were no ties at tolerance 1e-10. The stripe completion also restores part of the true bill edge before diverging. These comparisons do not isolate the contributions of added ink, shared contour, and destination.

[Incomplete and completed drawings](../../outputs/pelican_contour_grouping/bill_tip_vs_incomplete.png) · [Absolute similarities and changes by layout](../../outputs/pelican_contour_grouping/bill_tip_vs_incomplete.csv)
