# Two-tone animal outline benchmark

The [implementation branch map](../../docs/research/CONTOUR_IMPLEMENTATION_BRANCHES.md) shows which methods carried into later stages, which comparisons are kept as baselines, and which paths run today.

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

## Step 2. Where do interrupted stripes point?

We tested six development portraits in three striped views each, with six plain views as controls. Both methods placed exactly 128 boundary guesses on each image. The script made every prediction from an anonymous two-tone image before opening the answer files.

The edge-only method ranked pixels by the strength of their local brightness change (a Sobel filter). The second method used the outer four pixels of the frame to estimate the direction of the stripes, their spacing, and the position of each dark-to-light transition. This assumes the frame shows background. It searched directions in one-degree steps and chose the direction for which frame pixels at the same distance across a band most often agreed in tone. The distance from one stripe edge to the next edge of the same polarity estimated the spacing of a full cycle.

For each expected stripe edge, the method followed it from each end of the frame. A stop required four initial matches and then a run of three mismatches between the observed tones and the expected stripe contrast. The method also placed guesses along straight segments between stops on neighboring stripe edges approached from the same end, up to 1.5 stripe cycles apart. Up to 64 of its 128 guesses came from stops or those segments. The remaining slots used the original edge ranking. Both methods spread guesses apart when possible and used the same fixed random ordering for ties. Plain views produced identical guesses under both methods.

Coverage is the percentage of reference outline pixels within two pixels of a guess. An off-outline guess is farther than two pixels from every reference outline pixel. Each row below combines the three striped views of one portrait, totaling 384 guesses per method.

| Portrait | Coverage, edges only | Coverage, with interruptions | Off-outline guesses, edges only | Off-outline guesses, with interruptions |
| --- | ---: | ---: | ---: | ---: |
| Platypus | 15.4% | 50.2% | 342 | 215 |
| Snake | 14.0% | 37.0% | 331 | 234 |
| Pelican | 14.5% | 28.7% | 329 | 228 |
| Capybara | 19.5% | 46.7% | 323 | 219 |
| Cat | 12.4% | 45.8% | 340 | 209 |
| Rooster | 9.5% | 41.0% | 357 | 217 |

Giving each striped image equal weight, mean whole-outline coverage rose from 14.2% to 41.6%. Coverage of outline pixels with a uniform 3 × 3 neighborhood rose from 1.7% to 35.0%. On the wide-dark views, the separately verified points that lost contrast into a dark band had 0.9% and 24.3% coverage respectively. On the wide-dark pelican both methods reached only one of 54 such points. The example figure shows how a straight connection between stops can cut across a bend. These results measure boundary-point localization on screened portraits with parallel stripes. They do not measure complete outline recovery or human use of the cue.

[Largest and smallest coverage gains](../../outputs/stripe_interruptions/examples.png) · [Per-image counts and stripe estimates](../../outputs/stripe_interruptions/per_view.csv) · [Predicted point masks](../../outputs/stripe_interruptions/guesses.npz)

## Step 3. How much should the connection bend?

We kept the Step 2 stripe stops and their pairings fixed. For each pair we tried five paths. One was straight. The other four bowed to either side, with the midpoint displaced by 10% or 20% of the straight-line distance between the stops. For stops 20 pixels apart, this gives midpoint displacements of 0, 2 or 4 pixels. The model could also leave a gap open.

The model compared the observed puzzle with the stripe pattern estimated from its frame. It sampled two and four pixels on either side of each candidate path. A path scored higher when the pixels on its background side followed the expected stripe pattern more closely than the pixels on its animal side. The direction from which the stripe was traced defined those two sides. Where another stripe stop was available immediately before or after the pair, we also scored how smoothly the path pointed toward that neighbor. The code adds the mean difference in stripe mismatch to half the difference between the mean directional agreement and the agreement at 45 degrees. With no neighboring stop, this second term is zero. We left the gap open if the best score was zero or negative. Tied positive scores favored the smallest bend, with a tie between equally small opposite bends leaving the gap open. These rules used only the puzzle. All predictions were made before reading the file key or reference outlines.

To check a gap, we located each stop's nearest point on the reference outline and followed the shorter of the two boundary routes between them. This local comparison assumes the two stops belong on that stretch of outline. A path passed when both stops lay within two pixels of the outline, at least 80% of its sampled points lay within two pixels of the reference stretch, and at least 80% of the reference stretch lay within two pixels of the path. The last condition catches a shortcut across a bend. The separate whole-outline comparison uses the original Step 2 definition and the same 128 guesses per image.

| Result across 256 pairs in 18 striped development images | Pairs passing |
| --- | ---: |
| Always use the straight path | 150 (58.6%) |
| At least one of the five paths passes, checked against the reference | 176 (68.8%) |
| Use the path chosen from the puzzle | 128 (50.0%) |

The rule chose 207 bends and 49 straight paths and left zero gaps open. A bend corrected 12 straight-path failures and spoiled 34 straight-path successes. Of the 80 pairs for which every path failed, 69 had at least one stop farther than two pixels from the outline. The other 11 had both stops within tolerance. Changing the bend alone cannot bring a misplaced endpoint within tolerance.

Mean whole-outline coverage across striped views fell from 41.6% with straight connections to 37.8% with the chosen paths. On outline pixels whose 3 × 3 neighborhood was uniform, coverage fell from 35.0% to 25.2%. The six plain controls produced identical guesses. On wide-dark views, mean coverage of verified losses into dark bands fell from 24.3% to 13.8%. The pelican rose from 1 to 12 of 54 such points, while the platypus fell from 47 to 26 of 154 and the snake from 19 to 5 of 96. On the longer circled pelican bill connection, the selected bend reduced the mean distance between the path and the reference stretch from 5.87 to 3.55 pixels, averaging distances in both directions. Its farther endpoint was already 2.24 pixels off the outline.

We also used the original pixel VSA (vector symbolic architecture) to measure each supplied drawing against the reference after prediction. We encoded the difference between the two drawings at the original image coordinates and measured the squared length of that vector. Smaller scores mean closer agreement. Each gap had six drawings, including an empty one for leaving it open. Across eight random assignments of 512-component pixel vectors, the VSA's lowest-scoring drawing had the fewest exact pixel mismatches on 246 to 254 of the 256 gaps per assignment, counting a tied minimum as agreement. The VSA scored the empty drawing strictly closer than every drawn path on 187 to 198 gaps per assignment. A line displaced by one pixel can leave the true pixel missing and add a second error beside it. Leaving that pixel blank incurs only the first error. The two-pixel geometric check therefore remains important for judging whether a path followed a nearby boundary.

The later resonator, a network that repeatedly updates estimates of shape and position together, has two measurable targets here. One is selecting among plausible bends. The other is estimating where the contour starts and ends. The count of 176 measures what was available at these fixed stops with the answer in hand. The count of 128 measures what the image-based rule recovered.

[Three example gaps](../../outputs/curved_connections/examples.png) · [Per-gap choices and reference errors](../../outputs/curved_connections/per_gap.csv) · [All five image-based scores per gap](../../outputs/curved_connections/candidates.csv) · [VSA comparisons with the reference](../../outputs/curved_connections/vsa_reference_scores.csv) · [Whole-outline counts per view](../../outputs/curved_connections/per_view.csv)

## Scoring a proposed connection by its local curves

Gestalt closure is the inference that separate visible fragments belong to a common boundary and continue through a gap. Here we tested one requirement for that inference. Given a reference arc and a proposed connection, can the scorer recognize the same bend when their interior pixels differ? We used the same 256 development gaps, the same five proposed paths and the option of leaving each gap open. OpenCV supplied the reference arcs by tracing the known silhouettes during evaluation. The scorer received ordered coordinates along each arc. The puzzle-based procedure that proposed the connections was fixed throughout.

To encode an arc, walk its length in eight equal steps. At each of the seven interior positions measure the direction of travel and the signed curvature, which is the change in direction divided by the distance traveled, in radians per pixel. A pixel staircase is lightly smoothed over at most 1.25 pixels before measuring. Nearby directions and curvatures produce similar vectors. Multiply each local vector by a fixed pattern of signs identifying its position along the arc, then sum the seven vectors and rescale the result to unit length. This preserves where the contour turns along its length. Moving the entire arc preserves its shape score. We compare both tracing directions so an OpenCV chain can start at either end.

Error is the squared distance between the two vectors. An identical curve scores 0. Blank is represented by a zero vector and scores 1 against a nonempty arc. Reference and candidate are scored in both traversal directions and their paired errors averaged for each possible alignment. We use the lower error. We chose a 512-component vector, a direction scale of 25 degrees, and a curvature scale of 0.06 radians per pixel before running the comparisons. These scales set how rapidly similarity falls as measurements differ. They have no calibration to a probability or to human judgments.

**Controlled bends.** We constructed six arcs spanning 24, 40 and 56 pixels and bending to either side. We moved each interior part of the nearby candidate by one or two pixels, then verified that its rasterized drawing shared exactly the two endpoints with the reference. Across the six arcs and eight random vector assignments, the curve VSA ranked the nearby curve ahead of blank, straight, a deeper bend and the opposite bend in all 48 comparisons with each alternative. It assigned the nearby curve errors from 0.034 to 0.409. The pixel VSA ranked blank ahead of the nearby curve on all 48 comparisons. The eight assignments test the stability of scoring on the same six shapes.

**Development portraits.** Each row reports the range across eight random vector assignments. A path passes the geometric check when both endpoints are within two pixels of the reference arc and at least 80% of each curve is within two pixels of the other. The straight and bowed alternatives included a passing path in 176 gaps. No proposed path passed in the other 80.

| Outcome | Pixel VSA | Local-curve VSA |
| --- | ---: | ---: |
| Blank wins outright, out of 256 gaps | 187–198 | 96–112 |
| Passing path wins with blank available, out of 176 possible | 54–65 | 101–115 |
| Passing path wins when a connection is required, out of 176 possible | 167–172 | 155–162 |
| Favors a connection where all five paths fail the geometric check, out of 80 | 2–5 | 34–41 |

For comparison, applying the same curve measurements directly without random vectors picked a passing path in 105 gaps with blank available and 162 when a connection was required. The new representation makes a similar bend worth drawing even when the line is displaced. When both models must draw, the pixel score more often finds a candidate that passes the position-sensitive check. This gives the later resonator a specific job. It should use visible edge chains to constrain which fragments join, where they join, and whether the proposed connection helps complete a common outline. The reference arc used for this scoring experiment would be available only for evaluation.

[Synthetic and animal examples](../../outputs/local_curve_vsa/examples.png) · [Synthetic control scores](../../outputs/local_curve_vsa/controls.csv) · [Development comparisons](../../outputs/local_curve_vsa/summary.csv) · [Every candidate and score](../../outputs/local_curve_vsa/development_scores.csv)

## Choosing which visible chain continues an outline

Each trial supplies an anonymous image with a gray disk covering a gap, an ordered starting chain and two possible destination chains (A and B). Each chain is a sequence of visible edge coordinates starting at the disk and running away from it. The task is to choose the destination that continues the starting outline. Models can also propose the shape of the missing path. The supplied baseline draws a cubic curve, a smooth connection whose directions at both ends agree with their visible chains.

**How trials are built.** The disk is erased before OpenCV traces the borders of dark regions. We discard the artificial rim and image-frame edges, then keep visible runs with at least six points. Both proposed connections must enter the disk, span at least six pixels and meet each chain at an angle of at most 65 degrees to the straight connection. The two choices must differ by at most five pixels in length and by at most 25 degrees at each end. Their destination tips must be at least four pixels apart. Directions are measured over the first five visible pixels of chain length. A and B are assigned with a fixed random seed.

**Two different tests.** In 16 controlled pairs, one stroke forms a closed outline and a second stroke ends elsewhere. We change which branch returns to the start outside the disk. Each pair has identical visible pixels within 29 pixels of the center, the same local chains and opposite answers. In the development portraits we add disks of radius 9 and 14 on a seven-pixel grid. We make all predictions first. Then the silhouette identifies trials where the starting and correct tips are within two pixels of the animal outline, at least six of seven samples from each follow it, and the shorter reference arc goes through the disk. The distractor tip is at least three pixels away, and at most one of its seven samples is within two pixels. We keep one trial per nonoverlapping disk in each view using a separate fixed random order. The answer key also records how much of the reference already lacked local contrast before the disk was added. This keeps imposed gaps distinguishable from the original stripe interruptions.

**What each method sees.** The local rule prefers the shorter join with smaller direction changes at its ends. The curve VSA compares each half of the proposed join with a continuation estimated from the nearest ten pixels of the visible chain on that side. The comparison uses the bend along each candidate, with one fixed assignment of 512-component vectors. The context rule follows the available chains. If exactly one candidate and the starting chain each reach the other's tip within 1.5 pixels around the outside of the disk, it chooses that candidate. Otherwise it uses the local rule. A tie earns half credit. This first context rule can recognize a loop that is visible everywhere except the trial gap. An outline interrupted in several places needs a model that can group more fragments.

**Development results.** Of 37,421 locally matched portrait proposals, 1,315 met the reference criteria. Keeping nonoverlapping disks left 136 trials from six animals (109 on striped images and 27 on plain images). The correct choice was A on 69 and B on 67. The median difference between the two options was 2.12 pixels in length, 13.84 degrees at departure and 8.45 degrees at arrival. Ninety-nine trials had at least one point on the reference arc whose original 3 × 3 neighborhood was uniform. Multiple views reuse each portrait, so these counts describe six development animals. The cow and dog remain reserved for checking.

| Trials | Local distance and directions | Local-curve VSA | Visible return, then local rule |
| --- | ---: | ---: | ---: |
| 32 controlled trials | 32 ties (50% with half credit) | 16/32 | 32/32 |
| 136 portrait trials | 83/136 | 75/136 | 87/136 |
| 99 with some contrast already missing | 54/99 | 49/99 | 56/99 |

Exactly one option visibly returned to the starting chain in 19 portrait trials. On those trials the context rule chose correctly 17 times and local geometry 13 times. The other 117 used the local rule. Even when supplied with the correct destination, the tangent-matched cubic passed the two-pixel shape test on only 83 of 136 portrait gaps after sampling it evenly by distance. These two outcomes let us test whether a future model improves fragment grouping, the drawn shape, or both.

**Replaying and grading.** Give a model the public JSON lines (one trial per line) and the masked images indexed by the same trial IDs. Coordinates are in image pixels, with x increasing rightward and y downward. For each trial, save an ID and a choice of A, B or tie. Optionally include an ordered path in original image coordinates, for example `{"id":"trial_0001","choice":"A","path":[[42,64],[55,63],[76,60]]}`. The grading command checks the complete ID set, scores each choice and measures supplied portrait paths against the withheld arc. It samples each proposed path evenly by distance so that long straight segments can be submitted with just their two endpoints. The synthetic controls grade grouping only.

[Public chains](../../outputs/edge_chain_choices/trials.jsonl) · [Masked images keyed by trial ID](../../outputs/edge_chain_choices/images.npz) · [Predictions](../../outputs/edge_chain_choices/predictions.csv) · [Scores](../../outputs/edge_chain_choices/summary.csv) · [Screening counts by view](../../outputs/edge_chain_choices/screening.csv) · [Answer key and reference arcs](../../outputs/edge_chain_choices/answers.jsonl) · [Illustrated trials with answers](../../outputs/edge_chain_choices/examples.png)

## Step 4. What grouping evidence survives the VSA encoding?

Use the frozen two-choice trials to ask whether a vector preserves the evidence that several visible fragments belong to one outline. The existing reference-arc experiment already shows that the local-curve VSA can recognize a displaced bend. In the 117 portrait trials with no unique visible return, the local geometry rule chose correctly on 70 and the local-curve VSA on 62. Those rules use different measurements, so their difference in accuracy leaves the effect of vector encoding unresolved.

1. **Make a matched comparison.** Give both scorers the same starting chain, candidate destinations, proposed curves and surrounding OpenCV fragments from the masked image. Record each fragment's endpoints in image coordinates, its ordered directions and bends, and which visible endpoints lie near one another. Score the same possible joins by comparing these measurements directly and by comparing their VSA encodings. Keep the evidence weights, allowable joins and tie rule fixed. The VSA scores supplied candidates. Each model saves its choices before the answer key is opened.
2. **Change one source of evidence at a time.** First compare ordinary chains with chains whose interior bend measurements have been shuffled among positions. Keep the measurements themselves, the endpoints and the connections between fragments fixed. Use independent shuffles for distinct chains and the same shuffled inputs for both scorers. Then restore the bend order and use the 16 existing pairs that switch the distant return route while preserving the local view. Count pairs where the model gets both answers right. This distinguishes sensitivity to the order of bends from sensitivity to which fragments connect.
3. **Test closure across a second break.** Add a small set of paired controls in which the outer route also has a gap. Keep the original two choices and their local pixels identical across each pair. Change a more distant fragment so that the smoother complete outline switches destinations. Verify that the single-visible-return rule ties or makes the same choice across the pair. Score the few possible joins directly before comparing vector encodings. If the direct rule cannot follow the change, inspect the available fragments and the grouping rule first.
4. **Report grouping and drawing separately.** Report the two choices side by side for each trial, including ties, disagreements and results by portrait. Repeat vector scoring with the same eight random vector assignments used for the local-curve experiment. Use 70/117 as the local baseline on the difficult subset and 87/136 as the context baseline on all portraits. In a separate shape diagnostic, fix the destination to the correct tip and give both scorers the current smooth curve plus the same straight and bowed alternatives from Step 3. Count how often a qualifying curve was available and how often each scorer selected one. The current smooth curve passes the two-pixel test on 83/136. Keep the cow and dog reserved until the scoring rules are fixed.

The deliverable is a table of decisions for direct and vector scoring, with an example where context changes the choice and an example where it fails. This gives Step 5 a fixed set of candidate joins and a direct score against which to test the resonator's updates. The original 20% weekly planning allowance applies to Step 4. Run the existing-trial comparison first and keep the second-break controls small.

### Matched comparison on the frozen trials

We scored the two original smooth joins on all 168 public trials. Each option received the mean of three similarities, with larger values preferred and a tie tolerance of 0.00000001. These weights were fixed before scoring. The direct scorer compared the measurements numerically. The VSA encoded the same measurements with eight assignments of 512-component vectors. Neither scorer received an animal identity, answer arc or correct destination. Predictions were saved before grading.

| Measurement | What the two scorers compare |
| --- | --- |
| Distance between tips | Compare the two tip positions with a distance scale equal to the gap diameter. The direct similarity falls smoothly from 1 as the tips move apart. |
| Local bend | At each end, take up to ten pixels of the visible chain and reflect them across the line perpendicular to the tip direction. This gives the expected continuation if the bend persists. Compare its seven ordered heading and signed-curvature measurements with the corresponding half of the proposed curve. Average the two ends. |
| Outside route | Retrace open fragments from the masked image. Test whether each selected chain ends near the other tip, or whether one additional visible fragment joins their far ends. Each short join must lie outside the disk and span at most six pixels. Score the two endpoint matches together on a two-pixel scale and keep the strongest route. A missing route contributes zero. |

For positions, direct scoring uses the exponential of minus half the squared scaled distance. The dot product of two vector position codes approximates that same similarity. Two endpoints are encoded together by adding their vector phases, which makes both endpoint matches matter. Local curve scoring uses the same direct similarity averaged at the seven positions, or the dot product of the existing local-curve vectors. Both scorers receive the same eligible routes and use three separate cue scores. This experiment tests how representing those measurements changes the choice; the search for eligible fragments is shared.

| Ordered measurements | Direct correct | VSA correct across 8 assignments | VSA choices agreeing with direct |
| --- | ---: | ---: | ---: |
| Controlled pairs, both worlds correct | 16/16 | 16/16 | 16/16 pairs |
| All development portraits | 78/136 | 75–81/136 | 124–131/136 |
| No unique visible return in the original benchmark | 61/117 | 58–64/117 | 105–112/117 |
| One unique visible return | 17/19 | 17/19 | 19/19 |

Across 114 of the 136 portrait trials, every vector assignment made the direct scorer's choice. The earlier geometry-and-return rule scored 87/136 overall and 70/117 in the difficult subset. It uses different measurements. We also replayed the earlier curve-only rule with its original proposed paths, changing only how curve similarity was computed. Its direct version scored 58/117 and its original vector assignment scored 62/117.

Adding the outside route to the direct scorer changed six portrait choices. Five corrections included the rotated-stripe capybara, where local measurements preferred B and the visible route supported the correct A. On the plain snake, an equally strong return shifted the choice from correct B to incorrect A. A closed image edge can belong to an internal feature. Among the 117 difficult trials, only one (the plain cat, trial 0124) admitted an outside route through an additional fragment. Its direct support was 0.010 out of 1 and the choice stayed B. This limits what this set can tell us about grouping across several breaks.

We also permuted the middle five of the seven observed heading-and-curvature measurements together, keeping the first and last measurements, endpoints, proposed curves and outside routes fixed. Four deterministic shuffles changed 4–7 direct portrait choices per shuffle and yielded 79–80 correct, compared with 78 in the original order. These trials showed no accuracy benefit from preserving that order under this rule. The second-break controls follow below. The separate multiple-shape comparison remains open.

[Visual examples](../../outputs/matched_chain_scores/examples.png) · [Per-trial matched decisions](../../outputs/matched_chain_scores/decisions.csv) · [Results by scorer, shuffle and portrait](../../outputs/matched_chain_scores/summary.csv) · [Blind scores for each cue](../../outputs/matched_chain_scores/predictions.csv) · [Earlier curve-only replay](../../outputs/matched_chain_scores/earlier_curve_scores.csv)

### Can a distant, disconnected stroke switch the local choice?

We built 48 pairs of synthetic line drawings. Three fixed strokes approach the original gray disk. A fourth, detached stroke sits in an interrupted stretch of the outer outline, leaving a short gap at each of its ends. Moving just this stroke makes the constructed outline continue to A in one version and B in the other. An independent check traced the source outline through the starting tip, both ends of the distant stroke and the correct destination. Both proposed local joins and all three marked chains were identical across each pair. The nearest changed pixel was at least 39.8 pixels from the center of the original disk. Erasing the detached stroke produced pixel-identical images with opposite source answers. Those copies test whether the scorer used the distant evidence.

We varied the distance from each end of the detached stroke to its intended neighbor (2, 4, 6 or 8 pixels, measured from pixel center to pixel center). In 32 pairs the two distant destination tips were 14 pixels apart. In a further 16 pairs they were only four pixels apart, so **both candidate routes** satisfied the existing six-pixel join limit. Each condition contains four rotations of two near-gap layouts. These transformations test direction and scale on constructed scenes; they do not represent independent animal portraits.

**What reached the scorer.** We first replayed the existing region-border extractor. It discarded the isolated stroke because its border never met the disk or frame. It also traced each of the three thin arms out and back to its starting tip. Both direct and vector scoring therefore solved zero complete pairs. As a diagnostic for these one-pixel line drawings, we took each OpenCV border trace, located its two physical tips (ink pixels with exactly one ink neighbor among the surrounding eight), and kept the ordered trace between them. This recovered the distant stroke in every pair. The marked tips, local curves, weights, distance limit and eight 512-component vector assignments remained the same. Neither extractor was given the location or identity of the distant stroke.

| Distant destination tips | Gap at each end | Pairs | Direct, both answers correct | VSA, both answers correct across 8 assignments |
| --- | ---: | ---: | ---: | ---: |
| 14 pixels apart | 2 px | 8 | 8 | 8 |
| 14 pixels apart | 4 px | 8 | 8 | 0–8 |
| 14 pixels apart | 6 px | 8 | 8 | 0–8 |
| 14 pixels apart | 8 px | 8 | 0 | 0 |
| 4 pixels apart, both routes eligible | 2 px | 8 | 8 | 8 |
| 4 pixels apart, both routes eligible | 4 px | 8 | 8 | 0–8 |

The table uses the physical-tip extractor. A pair counts only if the model switches and gets both answers right; a tie receives no pair credit. Direct scoring solved all 40 pairs with gaps within reach, including all 16 with two eligible routes. Each VSA assignment solved 16–40 of those 40. At eight pixels the search admitted neither route. Erasing the stroke eliminated all correct paired switches for both methods. The local score alone and the original single-visible-return rule could not identify both members of any pair.

For the 14-pixel destination spacing, direct support for the correct outer route fell from 0.368 at two pixels to 0.0183 at four and 0.000123 at six. The vector estimate of that support ranged from 0 to 0.197 at four pixels. At these small margins, the assignment of vectors could change the outcome. The controls establish use of a disconnected stroke through its two endpoint positions. They leave open whether the same representation can choose between equally close endpoints using the direction or curvature of the distant fragment.

[Matched scenes and distant detail](../../outputs/second_break_controls/examples.png) · [Scores by gap and vector assignment](../../outputs/second_break_controls/summary.csv) · [Checks on every pair](../../outputs/second_break_controls/pair_checks.csv) · [Public marked tips](../../outputs/second_break_controls/trials.jsonl) · [Displayed images](../../outputs/second_break_controls/images.npz) · [Blind decisions and cue scores](../../outputs/second_break_controls/predictions.csv) · [Source outlines for grading](../../outputs/second_break_controls/answers.jsonl)

## Uniform backgrounds below and above the face mean

The original plain control used pre-quantization gray level 160 for every portrait. For this comparison, we used four development faces and computed each face's mean grayscale level, weighting each pixel by the fraction occupied by the cutout. The two uniform fields were that mean minus or plus 40, rounded to the nearest gray level. The cutout and its position were identical in both conditions. With the original cutoff at 128, the darker fields displayed at 64 and the brighter fields at 192.

| Portrait | Face mean | Dark / bright field before quantization | Outline coverage on dark | Outline coverage on bright |
| --- | ---: | ---: | ---: | ---: |
| Platypus | 89.1 | 49 / 129 | 4.1% | 55.8% |
| Pelican | 144.6 | 105 / 185 | 57.2% | 25.8% |
| Capybara | 115.1 | 75 / 155 | 35.5% | 32.6% |
| Cat | 110.6 | 71 / 151 | 5.7% | 31.6% |

Coverage is the percentage of the true outline within two pixels of one of 128 guesses. The stripe-stop test found zero stops or candidate gaps on all eight images. Edge-only guesses, guesses with the stripe procedure enabled, and the straight and curved variants were identical for each image. Darkening or brightening the field changes which parts of the outline lose contrast. For example, the platypus disappears into the dark field along much of its silhouette, while the pelican's head and neck disappear into the bright field.

To test grouping without stripe cues, we used the same disk locations, OpenCV extraction, eligibility rules and scorers as in the two-choice benchmark. We retained qualifying disk locations shared by both conditions first, then added nonoverlapping locations within each condition. The dark images yielded 12 retained trials and the bright images 19. The correct-destination curve passed on 7/12 and 16/19, respectively. The earlier local geometry rule got 8/12 and 17/19. Matched direct scoring got 9/12 and 19/19. Across eight vector assignments the matched VSA got 8–10/12 on dark and 19/19 on bright. Only one pelican disk qualified in both conditions, and both scorers chose correctly in both views of that disk. These grouping totals describe different sets of eligible joins. The outline coverage above compares the same reference on both backgrounds.

[Face pairs](../../outputs/uniform_backgrounds/uniform_backgrounds.png) · [Outline scores](../../outputs/uniform_backgrounds/outline_scores.csv) · [Trial counts by portrait](../../outputs/uniform_backgrounds/join_screening.csv) · [Grouping scores](../../outputs/uniform_backgrounds/join_summary.csv)

## Before Step 5. Can one gap supply a meaningful test of the resonator?

The [JSON plan](pre_step5_plan.json) records the design, stopping rule and results. The first control asks whether the direction of a distant stroke can disambiguate two local joins. Both images in a pair keep all three marked chains, both endpoints of the distant stroke, and the distances to the two possible branches fixed. The right endpoint is about 4.47 pixels from either branch. Only the interior of the stroke changes. There are two local layouts, four rotations and two bend magnitudes. These are variations of a constructed scene.

The original Step 4 score gave identical scores in both worlds. We then measured the outgoing direction over the last five pixels of the extracted stroke and compared it with the direction toward each branch. Adding this measurement with the same weight as each existing cue let direct geometry and every one of eight 512-component VSA dictionaries choose correctly in both worlds of all 16 pairs. Erasure eliminated every paired switch. This establishes sensitivity to the terminal direction of a detached stroke in these controls. The bend of the stroke also changes here, so the experiment does not isolate curvature independently of direction. [Control images](../../outputs/pre_step5/direction_examples.png) · [Input checks](../../outputs/pre_step5/direction_checks.csv)

On the earlier controls where the stroke changes position, direct geometry solved all 40 pairs within the six-pixel reach limit. Across eight vector dictionaries, the median was 24/40 at 512 components (range 16–40) and 28/40 at 2048 (range 20–32). Both widths missed every pair beyond the reach limit. A larger vector still leaves choices sensitive to the dictionary when the route signal is weak. [Paired results by separation](../../outputs/pre_step5/width_summary.csv)

On the six development portraits we scored the same two destinations and six curves per destination using the original Step 4 cues. The six curves were the cubic aligned with the two visible tips, a straight line and four arcs with different signed bends. We saved the full table and winners before grading. To pass, both proposed endpoints must be within two pixels of the reference, and at least 80% of each curve must lie within two pixels of the other. There were no tied winning curves on the 136 portrait gaps.

| What is supplied or chosen? | Direct geometry | VSA across eight dictionaries |
| --- | ---: | ---: |
| At least one of the six curves passes at the correct tip | 124/136 | Same menu |
| Fixed cubic at the correct tip passes | 83/136 | Same curve |
| Select a passing curve given the correct tip | 78/136 | 74–78/136 |
| Select the correct tip while also choosing the curve | 79/136 | 75–81/136 |
| Both the chosen tip and curve pass | 47/136 | 46–49/136 |

The extra shapes made 41 previously missed gaps drawable. When choosing the bend with the destination supplied, direct geometry rescued 11 cubic misses and lost 16 cubic successes. Across dictionaries the VSA rescued 8–12 and lost 14–21. Each rule can therefore benefit from a different bend on individual gaps while frequently overlooking one that fits. Twelve gaps had no passing shape in the menu. The cow and dog check portraits remain reserved. [Examples](../../outputs/pre_step5/shape_examples.png) · [Results per animal and dictionary](../../outputs/pre_step5/shape_summary.csv) · [Blind candidate scores](../../outputs/pre_step5/shape_scores.csv)

For Step 5, a **bound vector** represents one destination and one shape by multiplying their two vectors component by component. Exhaustively testing all twelve products recovered 96/96 supplied combinations across eight dictionaries. Giving equal weight to any two products returned both tied for first in all 528 cases. We also tested storing the twelve observed contour scores in one vector. A simple weighted sum preserved the preferred contour on 87–108 of 136 portraits. Correcting the weights for the measured overlap among the twelve product vectors preserved every winning set on all 168 public trials and all eight dictionaries. The largest error when reading back the mean-subtracted scores was below 3 × 10⁻¹⁶.

This gives Step 5 a controlled input. The first dictionary's saved file holds the destination vectors, shape vectors, candidate names, trial IDs and one observation vector per trial. The score for a candidate can be read by taking the dot product of the observation with its destination-times-shape product normalized to unit length. Compare the resonator's recovered destination and bend with the exhaustive winner, then separately grade its contour. The observation was constructed after scoring all twelve candidates, so it can test search errors but cannot establish faster image processing or direct inference from an unmarked scene. [Saved observations](../../outputs/pre_step5/step5_observations_seed0.npz) · [Score transfer across dictionaries](../../outputs/pre_step5/score_transfer_summary.csv) · [Machine-readable results](../../outputs/pre_step5/results.json)

## Side experiment. A 1/f power density prior

Here spatial frequency (f) measures cycles per pixel. We used the literal target **P(f) = C/f**, so doubling the frequency halves its power density. We averaged the squared magnitudes of the two-dimensional Fourier coefficients over orientations at each frequency. This definition matters when comparing with photographs, where the reported average density is often closer to 1/f² and varies by scene category. [Torralba and Oliva, *Statistics of natural image categories*](https://web.mit.edu/torralba/www/ne3302.pdf)

We used the 18 striped and six plain development images. The whole-image filter adjusted the strength of spatial patterns with wavelengths of 4–16 pixels, preserving their Fourier phases and their combined power in that band. Reflecting image boundaries reduces discontinuities where the transform repeats. The local filter applied the same operation in overlapping 32 × 32 neighborhoods spaced eight pixels apart. A neighborhood received half weight when its measured power departed from a fitted 1/f line by three decibels on average in the root-mean-square sense. Constant neighborhoods received zero weight. We blended the adjustments and confined every output gray level to its original quantizer bin. All filtered PNGs reproduce their input puzzle exactly when quantized again.

| Mean on 18 striped views | Two-tone input | Whole-image filter | Local filter |
| --- | ---: | ---: | ---: |
| Power slope over wavelengths of 4–16 pixels | −2.75 | −1.00 | −2.24 |
| Whole outline within two pixels of a guess | 14.2% | 27.4% | 29.9% |
| Originally flat outline within two pixels of a guess | 1.7% | 3.5% | 4.4% |
| Mean exterior light-minus-dark stripe contrast in gray levels | 128.0 | 116.0 | 125.5 |
| Root-mean-square gray-level error inside the face | 35.6 | 41.3 | 36.3 |

Each method placed 128 guesses using the same edge detector and spacing rule as Step 2. The flat subset uses the input's 3 × 3 neighborhood. After shuffling the local filter's gray levels within each original tone, mean whole-outline coverage ranged from 13.7% to 16.6% across eight shuffles. The spatial arrangement of the adjustments contributed to the gain. The pre-quantization striped originals had a mean slope of −2.94 in this band, and neither filter improved grayscale accuracy inside the face. The spectral adjustment helped locate existing boundary structure while offering little evidence for the erased stretches. The development views reuse six animals.

[Examples and spectra](../../outputs/one_over_f_density/examples.png) · [Filtered images](../../outputs/one_over_f_density/local/) · [Neighborhood match weights, bright means closer to 1/f](../../outputs/one_over_f_density/local_match/) · [Summary](../../outputs/one_over_f_density/summary.csv) · [Per-image measurements](../../outputs/one_over_f_density/per_image.csv) · [Shuffle control](../../outputs/one_over_f_density/local_shuffle.csv)

### Uniform fields and pure gradients

We kept all six development portraits at the same positions and repeated both filters on 12 uniform and 24 gradient views. The uniform fields had gray level 95 or 160. Each gradient was a single linear change between those levels, increasing to the right, left, down or up. In the absence of a face, quantization turns each gradient into a single step. All predictions used the same 4–16 pixel wavelengths, neighborhood weights and edge-guess budget as the striped run.

| Background | Whole-outline coverage, input / global / local | Originally flat outline coverage, input / global / local | Mean power slope of original grayscale |
| --- | --- | --- | ---: |
| Uniform | 33.0% / 33.1% / 33.9% | 3.4% / 4.2% / 4.1% | −2.65 |
| Linear gradient | 34.0% / 34.7% / 35.1% | 3.0% / 4.7% / 3.6% | −2.64 |

The magenta dash-dot curve in every right-hand plot measures the grayscale composite before quantization, on the same axes as the filtered curves. The green dashed line is the in-band 1/f target. For a gradient without a face, the local filter retained just two tones. The whole-image filter generated 24 gray levels but scarcely changed the gray-level error against the smooth ramp (48.58 to 48.57). A second ramp spanning 64–191 gave exactly the same two-tone input as the 95–160 ramp in every orientation. The observation alone cannot distinguish these original ramps.

[Snake and cat with their original spectra](../../outputs/one_over_f_density/simple_backgrounds/examples.png) · [All six animals by background](../../outputs/one_over_f_density/simple_backgrounds/by_animal.csv) · [Background-only controls](../../outputs/one_over_f_density/simple_backgrounds/background_only.csv)

### Generated scenes compared with the animal faces

We kept the first generated image in each of five categories. Each square image was converted to grayscale, resized to 128 × 128 with Lanczos resampling, then quantized with the portraits' fixed cutoff of 128 and display tones of 64 and 192. We measured the orientation-averaged two-dimensional power density with the same reflected borders used for the portraits. A straight-line fit to log power versus log spatial frequency over wavelengths of 4–16 pixels gives the slope. A power density proportional to 1/f has slope −1. The dashed reference line in each plot has its height fitted to the original grayscale power over the same band.

| Full scene | Grayscale slope | Two-tone slope |
| --- | ---: | ---: |
| Mountain range | −2.45 | −1.89 |
| Forest | −2.29 | −1.71 |
| Riverside | −2.16 | −1.82 |
| Beach | −2.28 | −1.68 |
| Urban city | −1.91 | −1.55 |
| Mean across the five scenes | −2.22 | −1.73 |

The six development portraits on uniform fields averaged −2.65 before quantization and −2.21 afterward. On stripes they averaged −2.94 and −2.75. We also compared 32 × 32 windows at eight-pixel spacing to keep the animal backgrounds out of the comparison. Inside each face every pixel in a window had to have at least 95% opacity, and we measured the grayscale foreground directly. Averaging within each image first gave −2.00 for scene windows and −2.60 for face interiors before quantization. The cat averaged −1.80, close to the city's −1.82. There were 129 usable grayscale face windows and 845 grayscale scene windows. After quantization, 74 scene windows had insufficient frequency content for a slope.

These are five generated examples and six prepared portraits. The difference in this sample is compatible with expectations that vary by image content. Forest and beach had nearly identical whole-image slopes. Testing whether a category hint changes an observer's expectation requires giving different hints for the same two-tone input and comparing the frequency content of the reconstructions they select.

[Scene assets and prompts](../../assets/grayscale_images/natural_scenes/) · [Original and two-tone spectra](../../outputs/natural_scene_spectra/comparison.png) · [Per-scene scores](../../outputs/natural_scene_spectra/scene_scores.csv) · [Matched comparisons](../../outputs/natural_scene_spectra/group_summary.csv)

### Filtering two-tone faces with their own original power density

We used nine backgrounds for each of six development faces, giving 18 striped, 12 uniform and 24 gradient views. Each two-tone image supplied the Fourier phase, which carries information about where changes in brightness occur. The grayscale original supplied the mean power at each spatial frequency, averaged over orientations. We multiplied the two-tone image's Fourier coefficients at each frequency by the square root of the desired-to-observed power ratio. We kept its mean during filtering, then rounded the result and confined each pixel to its original dark or light range. All 108 saved filtered images reproduced their two-tone input exactly when quantized again.

| Power used by the filter | Gray-level error inside the face | Originally hidden outline reached |
| --- | ---: | ---: |
| Unfiltered two-tone input | 35.56 | 2.67% |
| Original power at wavelengths of 4–16 pixels | 33.30 | 3.47% |
| Original total contrast across all scales | 27.68 | 2.67% |
| Another face's power across all scales | 31.82 | 4.51% |
| Same face's power across all scales | 25.25 | 5.57% |

Gray-level error is the root mean squared difference from the original inside the face mask, on a 0–255 scale. The outline measure counts reference outline pixels with a uniform 3 × 3 neighborhood in the input that fall within two pixels of one of 128 edge guesses. Results average views equally. For the other-face control, we composited each of the other five animals onto the exact same background, filtered the recipient with each spectrum separately and averaged the five scores for that view. The same face's spectrum beat this average on gray-level error in all 54 views and beat all five alternatives in 48.

Matching the 4–16 pixel band brought the mean fitted slope from −2.409 to −2.742 (original −2.743). The full-spectrum result had a similar slope, −2.737, and substantially lower gray-level error. Matching only wavelengths shorter than 4 pixels gave a face error of 29.40, compared with 34.92 for wavelengths longer than 16 pixels. A single contrast adjustment accounted for much of the full-spectrum improvement in gray levels, while leaving edge coverage at its input value. Even with the exact original spectrum, the edge detector reached only 5.57% of the hidden contour. This experiment measures what access to the original power can supply. A category hint would have to predict that power from other examples.

[Examples and fitted slopes](../../outputs/original_face_density/examples.png) · [Full-spectrum filtered faces](../../outputs/original_face_density/own_full/) · [Band-filtered faces](../../outputs/original_face_density/own_band/) · [Summary by background](../../outputs/original_face_density/summary.csv) · [Per-image results](../../outputs/original_face_density/per_image.csv) · [Individual donor scores](../../outputs/original_face_density/donor_scores.csv)

## Reproduce

From the project root, run the following command with the project's NumPy, SciPy, Pillow and OpenCV environment. Supply a fresh output directory for a second copy.

```powershell
python -m computationalExperiments.recovery_from_grayscale_quantization.make_outline_benchmark --output outputs/animal_outline_benchmark_repeat
python -m computationalExperiments.recovery_from_grayscale_quantization.score_dark_contour_repairs --benchmark outputs/animal_outline_benchmark_repeat
python -m computationalExperiments.recovery_from_grayscale_quantization.run_stripe_interruptions --benchmark outputs/animal_outline_benchmark_repeat
python -m computationalExperiments.recovery_from_grayscale_quantization.run_curved_connections --benchmark outputs/animal_outline_benchmark_repeat
python -m computationalExperiments.recovery_from_grayscale_quantization.score_local_curves --benchmark outputs/animal_outline_benchmark_repeat --step3 outputs/curved_connections
python -m computationalExperiments.recovery_from_grayscale_quantization.edge_chain_choices --benchmark outputs/animal_outline_benchmark_repeat
python -m computationalExperiments.recovery_from_grayscale_quantization.edge_chain_choices --replay outputs/edge_chain_choices/trials.jsonl --output outputs/edge_chain_replay
python -m computationalExperiments.recovery_from_grayscale_quantization.edge_chain_choices --evaluate outputs/edge_chain_replay/baseline_submission.jsonl --answers outputs/edge_chain_choices/answers.jsonl --output outputs/edge_chain_replay
python -m computationalExperiments.recovery_from_grayscale_quantization.matched_chain_scores
python -m computationalExperiments.recovery_from_grayscale_quantization.second_break_controls
python -m computationalExperiments.recovery_from_grayscale_quantization.pre_step5
python -m computationalExperiments.recovery_from_grayscale_quantization.uniform_backgrounds
python -m computationalExperiments.recovery_from_grayscale_quantization.one_over_f_density
python -m computationalExperiments.recovery_from_grayscale_quantization.one_over_f_backgrounds
python -m computationalExperiments.recovery_from_grayscale_quantization.natural_scene_spectra
python -m computationalExperiments.recovery_from_grayscale_quantization.match_original_face_density
```
