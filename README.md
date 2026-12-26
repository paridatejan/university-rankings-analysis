# University Rankings: Recovering the Formula Behind the Score

**Can a model predict a university's overall ranking score, and what does it learn when it does?**

An R project using Times Higher Education (THE) World University Rankings 2024 data for 2,673 universities. It started as MSc Data Science coursework at Northumbria University in 2025. I later rebuilt and extended it.

## Key findings

- **Linear regression predicts the score almost perfectly, because the score is a formula.** The overall score is a weighted average of five component scores. The model recovered all five published weights to within 0.05 percentage points.
- **It works on universities it never saw.** Trained on 201 universities with exact scores, it placed 1,689 of 1,703 others (99.2%) inside their published score band.
- **Random forest is the wrong tool here.** It scored well in cross-validation (R² 0.95) but got 0 of 1,703 right on the band test. Tree models can't predict below the lowest score they were trained on.
- **Without the component scores, prediction is weak.** Size, staffing, international share and gender mix explain at most 29% of the variation.

![Linear regression follows the published bands, random forest stays near 60](figures/band_test.png)

## Results

10-fold cross-validation on the 201 universities with an exact score:

| Features | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| Component scores | Linear regression | 0.03 | 0.03 | 1.00 |
| Component scores | Random forest | 2.28 | 1.60 | 0.95 |
| University profile only | Linear regression | 9.86 | 7.85 | 0.13 |
| University profile only | Random forest | 8.91 | 7.21 | 0.29 |

Weights learned from the data against the [published 2024 methodology](https://www.timeshighereducation.com/world-university-rankings/world-university-rankings-2024-methodology):

| Component | Estimated | Published |
|---|---|---|
| Teaching | 29.54% | 29.5% |
| Research environment | 28.96% | 29% |
| Research quality (citations) | 30.02% | 30% |
| Industry | 3.98% | 4% |
| International outlook | 7.52% | 7.5% |

![Actual against predicted scores](figures/actual_vs_predicted.png)

## Method

1. **Clean:** read `n/a` as missing, and split `overall_score` into exact values (201), bands such as `9.7-22.7` (1,703) and unranked (769).
2. **Compare:** linear regression and random forest (500 trees), using the same folds.
3. **Explain:** fit the five components alone and compare the weights with the published ones.
4. **Test:** predict the 1,703 banded universities, all of which score below the training range.

## What changed from the coursework

- **Corrected the conclusion.** My report said random forest performed better. Its own results showed the opposite: RMSE 0.04 for linear regression and 3.28 for random forest.
- **Explained the near-perfect fit.** It isn't overfitting. The target is calculated from the inputs.
- **Added** cross-validation, the band test and the profile-only models.
- **Rewrote the code.** I no longer had the original script, so `R/analysis.R` is a new version based on the report.

## Limitations

- With the component scores included, this explains how a ranking is built. It doesn't measure university quality.
- The 201 training universities are all top-ranked, so the profile-only results may not apply to the rest.
- Fourteen universities fall outside their band. The published formula misses the same number, which points to the source data rather than the model.

## Run it

The dataset isn't included because it belongs to THE. See [`data/README.md`](data/README.md) for the format needed.

```bash
Rscript -e 'install.packages(c("randomForest", "ggplot2"))'
Rscript R/analysis.R
```

Results are saved to `results/` and charts to `figures/`.

## Author

**Tejan Kumar Parida**, MSc Data Science · [LinkedIn](https://www.linkedin.com/in/tejanparida) · [GitHub](https://github.com/paridatejan)
