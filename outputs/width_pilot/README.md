# When does changing similarity help?

These exploratory runs change how quickly similarity falls with feature distance. The number of active coordinates stays at 512 per encoding. Switching can require computing two encodings and assumes the original input is still available. The runs test accuracy only. They do not establish a saving in time or memory.

## Contour completion

Run `python -m computationalExperiments.widths.width_pilot` from the [ConvolutedCousinOfCNN project](../../../ConvolutedCousinOfCNN/README.md). The script uses the existing natural gaps and checks all 225 original direct and random-feature decisions against the saved integrated results for correct endpoint, recovery given the endpoint, and full recovery.

Each factor w multiplies both the original heading and curvature tolerances. The expected similarity for a difference d in the original scaled features is exp(−‖d‖²/(2w²)). The reflected guides, proposals, 513 arc positions, proximity scores, random projections, and phases stay fixed. A larger w also changes the relative influence of shape and proximity on endpoint choices.

Select the destination of the best scoring proposal at the first width. Then rank proposals for that destination at the second width. All tied winners must pass. The nine combinations include three fixed settings. The conditional score uses the correct destination for diagnosis only.

| Width for endpoint | Width for bend | Correct endpoint | Bend given correct endpoint | Full recovery |
|---|---|---|---|---|
| 1 | 1 | 153 | 116 | 93 |
| 0.5 | 0.5 | 151 | 126 | 103 |
| 2 | 2 | 160 | 121 | 98 |
| 2 | 0.5 | 160 | 126 | 105 |
| 0.5 | 2 | 151 | 121 | 91 |
| 1 | 0.5 | 153 | 126 | 108 |

Each count covers 25 gaps with eight random draws each. The two extra full passes for 2 then 0.5 compared with fixed 0.5 both came from the single rooster gap. The maximum of 108 was identified on the full data and is descriptive.

In each of six folds, choose the pair with the most full passes across the other five animals, breaking ties in favor of fixed widths, starting with 1. The fixed search allowed three choices and the flexible search allowed all nine. Across held-out animals, the fixed search scored 96/200 and the flexible search 94/200. For the direct Gaussian calculation these counts were 12/25 and 13/25. The full data were used in previous project development. These folds test setting selection within that benchmark.

See [all widths](summary.csv), [individual outcomes](trials.csv), and [held-out selections](held_out.csv).

## Digit recognition and exact recovery

Run `python -m computationalExperiments.widths.digit_width_pilot` from the same root with scikit-learn installed. This separate test uses the bundled 8 by 8 digits, binarized at intensity 8, with 1,078 training, 359 validation, and 360 test images. Eight random banks reuse the same split.

Each pixel location has a row in a 64 by 512 matrix C of paired sine and cosine features. A binary row image p is stored as pC. Recognition chooses the nearest training class mean in this space. For recovery, compare the stored vector to each location code, giving pCCᵀ. Fit a threshold per width on validation pixel accuracy. The alternative linear decoder uses the pseudoinverse C⁺, a matrix computed from the location codes alone. When C has full row rank, pCC⁺ equals p in exact arithmetic. This noiseless test gives the encoder more dimensions than input pixels.

| Selection on validation images | Recognition | Exact image | Both correct |
|---|---|---|---|
| Fixed, equal weight on recognition and per-pixel accuracy | 83.06% | 94.58% | 78.58% |
| Flexible, same objective | 83.13% | 97.57% | 81.18% |
| Fixed, optimize both correct | 82.64% | 97.60% | 80.83% |
| Flexible, optimize both correct | 83.06% | 97.60% | 81.22% |
| Fixed, optimize recognition and use the inverse decoder | 83.13% | 100% | 83.13% |

The second selection objective was checked after seeing the initial results. Scores are exploratory means over the eight banks. Flexible policies can choose identical widths. See [per-bank results](digits.csv) and [width sweep](digits_grid.csv).
