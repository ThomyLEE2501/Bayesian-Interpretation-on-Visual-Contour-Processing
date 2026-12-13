# Recovering Missing Contours in Two-Tone Images with a Vector Function Architecture

## Introduction

![Dallenbach cow.](ambiguous-cow.png)

**Figure 1.** Dallenbach’s cow.


**Can you see the cow?** Where is the top of the cow’s head in Figure 1? At first we may see only irregular patches. Once we recognize the cow, we can follow the outline of its head across the uniform gray region between the ears, even where there is no change in brightness (Dallenbach, 1951). To study this cognitive phenomenon, we created similar gaps in animal portraits by quantization, reducing the image to two shades of gray. These two-tone pictures resemble Mooney images. Wherever the animal and background fell on the same side of the brightness threshold, parts of the boundary disappeared. How do we trace a boundary that we can no longer see?

**What changes when we see the cow?** Hsieh et al. (2010) found that recognizing an object changed the pattern of activity in early visual cortex even when the two-tone image stayed the same. Lazarova et al. (2025) asked observers to draw the hidden lower-right quadrant of six Mooney images before and after seeing the corresponding grayscale pictures. For five of the six images, independent raters judged the later drawings significantly closer to the originals. These findings raise a question about the cow. How much of its outline can we recover from the visible edges alone, before we know what the image depicts?

**Good continuation** is the tendency to group edges that line up along a smooth path. The relative orientation of neighboring elements affects how readily observers see them as one contour (Field et al., 1993). In natural images, the positions and directions of neighboring edges also help predict which elements observers group together (Geisler et al., 2001). Theories of visual interpolation describe how a smooth curve can connect separated boundary fragments (Kellman & Shipley, 1991).

The cow illustrates two decisions. Starting at the left edge of the gap, which fragment on the right should the outline reach? Once we choose a destination, should the outline run straight across or rise between the ears?

**Representing a continuous change in shape.** In a *vector symbolic architecture* (VSA), a common way to represent distinct symbols is to assign each an independent random vector. In high dimensions these vectors tend to be nearly perpendicular, or *quasi-orthogonal*, meaning that their normalized dot products cluster around zero (Kanerva, 2009). If each distinct heading received its own independent vector, a one-degree turn and a right-angle turn would both have an expected similarity of zero to the original direction.

A *vector function architecture* (VFA) lets us choose how similarity changes with distance (Frady et al., 2021). We used random Fourier features to make the expected dot product decrease smoothly as two curves diverge in direction or curvature (Rahimi & Recht, 2007).

Schlegel et al. (2025) preserved the order of features in a time series by pairing each feature vector with a vector encoding when it occurred. We treated a contour as a sequence of measurements indexed by distance along the curve. At each normalized arc length $r$ measured from a tip, we compared the horizontal and vertical components of direction $h_x,h_y$ and signed curvature $\kappa$, the change in heading per pixel.

**Does the far edge help us choose the destination or the bend?** We scored each proposed join against two guides constructed from visible information. One extends the visible edge at each tip by reflection. The other follows the starting direction and reaches the destination without using its edge direction. We predicted that reflection would help most when choosing between destinations. If so, its advantage in recovering the full contour should shrink when we supply the correct destination.

We used the cow to illustrate how local matches accumulate along a proposed curve. We then tested both guides on 25 gaps in six other portraits. The original outlines determined which gaps qualified and how we graded each choice. The model ranked the proposals using only the visible fragments and the supplied tips.

## Methods

**Proposing joins.** We traced the visible boundary in both directions at the start and at each possible destination (Tips A and B in Figure 2). For each pair of traces we proposed up to six joins. Bow percentages give the midpoint offset as a fraction of the distance between tips. The signs indicate opposite sides of the straight line.

- Straight line
- Bow of +10%
- Bow of −10%
- Bow of +20%
- Bow of −20%
- Cubic Hermite curve, when eligible

![Two cubic Hermite curves leave the same starting point and reach different tips.](cow_hermite_tips.png)

**Figure 2.** Cubic Hermite curves match both endpoint directions. We required at least six pixels between tips and both directions within 65° of the line of travel. The join to Tip B (72.5°) is shown and scored only for illustration.

**Constructing guides.** We estimated direction from the first five pixels of each visible trace. Reflection mirrored each trace across the line through its tip perpendicular to that direction. The quadratic guide followed the starting direction and reached the chosen tip with a free arrival direction. We scored both guides from both ends. For 10 of 1,216 proposals the starting trace pointed directly away from the destination, so we used reflection.

![For each destination, identical Hermite proposals are compared with reflected and quadratic guides and their similarity profiles.](cow_guide_profiles.png)

**Figure 3.** Each row holds the blue join fixed. Dashes on the image show the guide segments scored at both tips. The numbers above the images give the signed areas under the corresponding profiles at right. For Tip B, the quadratic guide follows the arriving curve more closely.

At each tip we compared up to 10 pixels, limited by the shortest of the trace, guide and half-join. We smoothed the coordinates and fitted a series of smoothly joined cubic curves.

At each fraction of distance traveled, we measured the unit heading and signed curvature, the change in direction per pixel. We scaled these three measurements so a 25° heading difference and a curvature difference of 0.06 radians per pixel contributed equally to squared distance.

**Random Fourier features (RFFs).** Let $x$ and $y$ be vectors containing the scaled heading components and curvature at corresponding positions. For each of 512 features, we drew standard normal weights $\omega$ and a phase $b$ uniformly from $[0,2\pi)$, shared across curves and positions. With $A=\omega^\top x$ and $B=\omega^\top y$, the cosine product becomes

$$
\cos(A+b)\cos(B+b)=\frac{1}{2}\cos(A-B)+\frac{1}{2}\cos(A+B+2b).
$$

The second term averages to zero over the phase. Since $A-B$ is normally distributed with mean zero and variance $\|x-y\|^2$, averaging the first term over the weights gives $\frac{1}{2}\exp(-\|x-y\|^2/2)$. We doubled the mean cosine product to cancel the factor of one half (Rahimi & Recht, 2007). Equivalently, we took the dot product of two vectors of 512 cosines, each scaled by $\sqrt{2/512}$. With finitely many features the estimate can dip below zero, as in Figure 4.

**Numerical integration.** In Figure 4, we held Start and End fixed and varied the bend. At End, we traced the visible edge in the opposite direction from Figure 2. Both joins used the same reflected guides. The bow rises 9.8 pixels at its midpoint, 20% of the 49-pixel separation.

![Straight and upward-bowed joins across the cow’s upper gap, with reflected guides and the corresponding similarity profiles.](cow_integrated_similarity.png)

**Figure 4.** Yellow dashes extend the visible edges into the gap. Each green curve averages the matches at the two tips. The horizontal axis measures the fraction of each local comparison window traveled from its tip. **The signed area gives the shape score.**

We averaged the two tip similarities at each of 513 equally spaced positions. Each of the 512 trapezoids contributes its width times the mean of its two heights. For the upward bow, the first contribution was $(0.70195+0.70218)/(2\times512)=0.001371$ after rounding. Each interior height enters twice and each endpoint once. Summing gave a shape score of 0.371 for the bow and 0.103 for the straight line.

To reward proximity, we scaled the displacement to each destination by the mean distance to both alternatives. Averaging the cosines of 256 random Gaussian projections of this displacement gave proximity $P$. We selected the highest combined score and report it as the mean $(P+\mathrm{shape\ score})/2$. Both joins had the same proximity (0.626). Using unrounded values, the bow scored 0.498 and the straight line 0.364.

## Results on 25 missing contours

**Benchmark.** We tested six portraits, excluding the cow. Each had five brightness thresholds (80, 104, 128, 152 and 176) and uniform backgrounds 32 levels above or below each threshold. We found 150 gaps across 60 images. Each contained at least six consecutive outline pixels that lost a brightness contrast of eight or more levels. We retained 25 distinct gaps with visible edges on both sides, an eligible Hermite join and an alternative destination matched within five pixels of the true distance and 25° of each endpoint angle.

We scored the same proposals with both guides using eight shared sets of random weights per gap. A full pass required the correct destination, both endpoints within two pixels of the reference outline and at least 80% of each curve’s sampled points within two pixels of the other curve. All tied winners had to pass. A passing proposal existed for 23 gaps.

![Paired outcomes and full passes by gap, with one quantized example each for the cat, capybara, pelican, snake, rooster and platypus.](VFA-172L-results.png)

**Figure 5.** **A** shows percentages across 200 paired runs. The last pair of bars restricts the choice to the correct destination. **B** shows one quantized example per animal. Each numbered column represents one gap. Several gaps can come from one image. Darker cells indicate more passes.

**Choosing the endpoint and bend (Figure 5A).** Reflection selected the correct destination in 153 runs (76.5%) and the quadratic guide in 116 (58.0%). Full passes totaled 93 (46.5%) and 69 (34.5%), respectively. Both passed in 49 runs, reflection alone in 44, the quadratic alone in 20 and neither in 87. With the correct tip supplied, reflection passed in 116 runs (58%) and the quadratic in 110 (55%).

**Variation across gaps (Figure 5B).** Reflection led on eight gaps, the quadratic guide on three, and the two tied on fourteen. On snake gaps 05, 07 and 08, reflection passed all eight times and the quadratic guide never passed. Pelican gap 21 and snake gap 22 showed the reverse pattern. The snake accounted for 23 of the 24 extra passes with reflection (50 versus 27 in 96 runs). Across the other five portraits, reflection passed in 43 of 104 runs and the quadratic in 42.

## Discussion

The cow’s forehead illustrates two ways a completion can fail. A curve can leave the left ear smoothly and reach the wrong fragment, or it can reach the right ear with the wrong bend. We represented direction and curvature along each proposed join and integrated their similarity to a guide at both ends. With the destination left open, reflection led the quadratic guide by 12 percentage points in the full pass rate. Supplying the destination reduced that difference to 3 percentage points (Figure 5A). This pattern supports our prediction that following both visible edges helps most when deciding which fragments belong together.

**What does the far edge contribute?** Two fragments can lie equally far from the start yet point in different directions. Reflection tests how well the proposed curve continues each visible fragment. The quadratic guide reaches either destination by construction, with its arrival direction determined by the starting direction and the locations of both tips. The advantage of reflection fits with evidence that observers use the relative positions and orientations of edges to group them (Field et al., 1993; Geisler et al., 2001).

Reflection also preserves local bends. To separate their contribution from that of arrival direction, we could compare quadratic and cubic guides while holding the proposals fixed. The cubic would match both endpoint directions without copying the full traces. If arrival direction accounts for most of the advantage, the cubic should approach reflection’s performance when competing tips are equally close but point in different directions.

**How far does the result generalize?** Quantization produced the most gaps in the snake portrait (35 of 150). We retained 12 of those 35 gaps (34.3%) and 13 of 115 (11.3%) from the other portraits. The 200 runs repeat 25 gaps, and gaps from a single portrait share visual features. We therefore report paired counts. The near tie across the other portraits leaves open how well reflection generalizes. A stronger test would sample equal numbers of gaps from new portraits and report the difference for each portrait. Two gaps lacked a passing proposal, limiting even a perfect ranking to 23 of 25 recoveries.

**A potential psychophysical experiment.** We could ask observers to select a tip and then trace the cow’s forehead. Before a second attempt, one group would see the grayscale photograph, another would hear “cow,” and a third would simply repeat the task. We could also supply the correct tip and measure the bend alone. If the photograph improves tracing even with the tip supplied, it would suggest that observers recover details of shape beyond knowing which fragments belong together.

**How could a semantic hint change the curve?** The current model would give the same scores before and after hearing “cow.” A cross-modal extension could learn associations between words and shapes from labeled portraits. Dalvi and Honavar (2026) linked pretrained language and image models for captioning while keeping both models fixed. We could similarly use a pretrained language model to represent each label and encode the outline between the ears relative to the two tips. We would compare words with words and curves with curves, allowing the two representations to have different dimensions.

For a new cue, we could weight stored curves by how closely their labels match the cue, then use their weighted average as an additional guide. This resembles the similarity-weighted retrieval used in random feature attention (Peng et al., 2021). On new portraits, we could compare correct labels, shuffled labels and no cue. If a word helps select a tip but the photograph also improves the bend, the two cues supply different information about the missing contour.

**How many dimensions does the VFA require?** In each run, we drew 512 random frequency vectors and their corresponding phases once and reused them at every position on every curve. For a fixed pair of curves and independent feature draws, the standard error of the integrated match decreases as $1/\sqrt{D}$, where $D$ is the number of features (Sutherland & Schneider, 2015). Increasing the count from 64 to 256 therefore halves the standard error.

Yi et al. (2025) tested when a classifier could stop computing features early. We could start with 64 features and double the count up to 512 only for close decisions. Holding proximity fixed, we would compare this rule with a fixed feature count at the same average cost. Does it reproduce the direct Gaussian ranking more often, and does it recover more outlines? Even a precise estimate can favor the wrong curve.

**What would we expect in observers?** Neural dimensionality measures how many independent directions of variation appear in a population’s activity (Badre et al., 2021). In a monkey memory task, it fell on error trials (Rigotti et al., 2013). We could test whether observers take longer to choose between closely matched tips and whether neural dimensionality changes with the difficulty of that choice. Our results suggest that the far edge can help select a destination. The next question is whether hearing “cow” helps an observer choose the bend once the destination is known.

## References

Badre, D., Bhandari, A., Keglovits, H., & Kikumoto, A. (2021). The dimensionality of neural representations for control. *Current Opinion in Behavioral Sciences, 38*, 20–28.

Dallenbach, K. M. (1951). A puzzle-picture with a new principle of concealment. *The American Journal of Psychology, 64*(3), 431–433.

Dalvi, A., & Honavar, V. (2026). Hyperdimensional cross-modal alignment of frozen language and image models for efficient image captioning. *arXiv*. https://arxiv.org/abs/2602.23588

Field, D. J., Hayes, A., & Hess, R. F. (1993). Contour integration by the human visual system: Evidence for a local “association field.” *Vision Research, 33*(2), 173–193.

Frady, E. P., Kleyko, D., Kymn, C. J., Olshausen, B. A., & Sommer, F. T. (2021). Computing on functions using randomized vector representations. *arXiv*. https://arxiv.org/abs/2109.03429

Geisler, W. S., Perry, J. S., Super, B. J., & Gallogly, D. P. (2001). Edge co-occurrence in natural images predicts contour grouping performance. *Vision Research, 41*(6), 711–724.

Hsieh, P.-J., Vul, E., & Kanwisher, N. (2010). Recognition alters the spatial pattern of fMRI activation in early retinotopic cortex. *Journal of Neurophysiology, 103*(3), 1501–1507.

Kanerva, P. (2009). Hyperdimensional computing: An introduction to computing in distributed representation with high-dimensional random vectors. *Cognitive Computation, 1*, 139–159.

Kellman, P. J., & Shipley, T. F. (1991). A theory of visual interpolation in object perception. *Cognitive Psychology, 23*(2), 141–221.

Lazarova, Y. Y., Huang, Y., Muckli, L. F., & Petro, L. S. (2025). Perceptual priors update contextual feedback processing in V1. *Topics in Cognitive Science*. https://doi.org/10.1111/tops.70018

Peng, H., Pappas, N., Yogatama, D., Schwartz, R., Smith, N. A., & Kong, L. (2021). Random feature attention. *International Conference on Learning Representations*. https://arxiv.org/abs/2103.02143

Rahimi, A., & Recht, B. (2007). Random features for large-scale kernel machines. *Advances in Neural Information Processing Systems, 20*, 1177–1184.

Rigotti, M., Barak, O., Warden, M. R., Wang, X.-J., Daw, N. D., Miller, E. K., & Fusi, S. (2013). The importance of mixed selectivity in complex cognitive tasks. *Nature, 497*, 585–590.

Schlegel, K., Rachkovskij, D. A., Kleyko, D., Gayler, R. W., Protzel, P., & Neubert, P. (2025). Structured temporal representation in time series classification with ROCKETs and hyperdimensional computing. *Data Mining and Knowledge Discovery, 39*, Article 90. https://doi.org/10.1007/s10618-025-01162-y

Sutherland, D. J., & Schneider, J. (2015). On the error of random Fourier features. *Proceedings of the 31st Conference on Uncertainty in Artificial Intelligence*, 862–871.

Yi, P., Yang, Y., Lee, C. Y., & Achour, S. (2025). Early termination for hyperdimensional computing using inferential statistics. *ASPLOS ’25*. https://doi.org/10.1145/3669940.3707254
