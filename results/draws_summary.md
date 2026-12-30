# HAM10000: does the effect survive redrawing the split?

Five draws of each split, one model per draw, training seed 42 throughout. Mean ± std over draws (min to max).

| | Split by lesion (honest) | Split by image (leaky) |
|---|---|---|
| Validation images with a sibling in training (share) | 0.000 ± 0.000 (0.000 to 0.000) | 0.412 ± 0.010 (0.398 to 0.423) |
| Validation balanced accuracy | 0.770 ± 0.013 (0.754 to 0.786) | 0.845 ± 0.023 (0.815 to 0.870) |
| **Test** balanced accuracy | 0.722 ± 0.015 (0.706 to 0.745) | 0.728 ± 0.013 (0.714 to 0.746) |
| **Validation − test gap** | 0.048 ± 0.015 (0.039 to 0.075) | 0.117 ± 0.024 (0.090 to 0.146) |
| Test macro AUC | 0.957 ± 0.003 (0.953 to 0.961) | 0.958 ± 0.002 (0.956 to 0.961) |
| Test melanoma AUC | 0.906 ± 0.009 (0.897 to 0.917) | 0.916 ± 0.004 (0.909 to 0.920) |
| Test melanoma sensitivity (val-chosen 90%-spec threshold) | 0.738 ± 0.037 (0.696 to 0.778) | 0.791 ± 0.016 (0.766 to 0.807) |
| …achieved test specificity | 0.875 ± 0.016 (0.852 to 0.896) | 0.866 ± 0.009 (0.855 to 0.877) |
| Test ECE after temperature scaling | 0.025 ± 0.011 (0.013 to 0.041) | 0.040 ± 0.006 (0.030 to 0.044) |

| Draw | Lesion: validation, test, gap | Image: validation, test, gap |
|---|---|---|
| 0 | 0.768, 0.722, +0.045 | 0.815, 0.720, +0.094 |
| 1 | 0.762, 0.723, +0.039 | 0.861, 0.714, +0.146 |
| 2 | 0.786, 0.745, +0.041 | 0.870, 0.746, +0.124 |
| 3 | 0.781, 0.706, +0.075 | 0.826, 0.736, +0.090 |
| 4 | 0.754, 0.714, +0.040 | 0.853, 0.723, +0.129 |

- **Extra gap from the leaky split:** +0.069 (95% CI +0.038 to +0.099; exact permutation p = 0.008, smallest possible with five draws each 0.008).
- Every leaky draw has a larger gap than every honest draw (smallest leaky 0.090, largest honest 0.075).
- Difference on validation +0.074, on test +0.006 (95% CI -0.014 to +0.026), image minus lesion.
