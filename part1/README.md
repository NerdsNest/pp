# Part 1 — Data Preparation and Exploration

## What this does

Loads the **Diamonds dataset** (53,940 rows × 10 columns — prices and physical
attributes of round-cut diamonds), cleans it, and produces exploratory data
analysis (EDA) with summary statistics and five saved plots.

- **Numeric target:** `price` (USD)
- **Categorical features:** `cut`, `color`, `clarity`
- **Numeric features:** `carat`, `depth`, `table`, `x`, `y`, `z` (dimensions in mm)

Source of the raw data: [`mwaskom/seaborn-data`](https://github.com/mwaskom/seaborn-data)
(the standard, widely mirrored copy of the ggplot2 `diamonds` dataset).
A local copy is included as `diamonds.csv` so the script runs offline; the
download command is also included below if you want to refresh it.

## Files

```
part1/
├── eda.py                  # main script: clean data, print summary, save plots
├── diamonds.csv             # raw input data (53,940 rows)
├── data/
│   └── diamonds_clean.csv   # cleaned output, used as input to Part 2
├── plots/
│   ├── price_distribution.png
│   ├── carat_vs_price_by_cut.png
│   ├── correlation_heatmap.png
│   ├── mean_price_by_quality.png
│   └── price_boxplot_by_cut.png
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# (optional) refresh the raw data:
curl -o diamonds.csv https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv

python eda.py
```

This prints cleaning/summary output to the console and writes the cleaned
CSV and all five plots to disk. No API keys or environment variables are
needed for this Part.

## Data cleaning decisions

| Step | Rows affected | Rationale |
|---|---|---|
| Drop exact duplicate rows | 146 | Re-entered records, not genuine repeat observations |
| Drop rows with `x`, `y`, or `z` = 0 | 19 | A diamond cannot have zero length/width/depth — data-entry errors |
| Drop extreme `y`/`z` outliers (> 3× the 99th percentile) | 3 | e.g. one row had `y = 58.9mm` against a typical range of 3–9mm — almost certainly a misplaced decimal, not a real stone |
| Cast `cut`, `color`, `clarity` to **ordered** categoricals | — | These have a natural quality ranking (Fair→Ideal, J→D, I1→IF), which matters for later encoding in Part 2 |

Final cleaned shape: **53,772 rows × 10 columns**. No missing values were
present in the raw data (verified via `isna().sum()`), so no imputation was
needed — the only issues were structural/logical, not absent values.

## Key findings

1. **Carat dominates price.** Correlation with `price`: `carat` = 0.92,
   `x`/`y`/`z` (size dimensions) ≈ 0.88–0.89, while `depth` (−0.01) and
   `table` (0.13) are nearly uncorrelated with price. Size is by far the
   strongest single predictor — see `correlation_heatmap.png`.

2. **Price is right-skewed**, with a long tail toward high-end stones
   (`price_distribution.png`). Most diamonds cluster under $5,000, but a
   meaningful minority reach up to ~$19,000. This suggests a log-transform
   of `price` may help a regression model in Part 2.

3. **A quality-grade paradox**: when you look at raw *mean* price grouped by
   `cut` or `color` (`mean_price_by_quality.png`), "Fair" cut stones and
   lower color grades (J, I) sometimes show *higher* average prices than
   "Ideal" cut / top color grades. This isn't because worse quality is worth
   more — it's because larger (higher-carat) rough stones are harder to cut
   and grade well, so bigger stones skew toward lower quality grades. Carat
   is a confounder: within any fixed carat range, better cut/color/clarity
   does command a higher price. This is a good illustration of why
   univariate grouping can mislead, and motivates controlling for carat in
   any downstream model (Part 2).

4. **Cut quality narrows price spread less than expected** — the boxplot
   (`price_boxplot_by_cut.png`) shows heavy overlap in price range across
   cut categories, again because carat swamps the cut effect at the
   aggregate level.

## Notes for Part 2

`data/diamonds_clean.csv` is the cleaned dataset carried forward. The
ordered categorical dtypes for `cut`/`color`/`clarity` are preserved in the
CSV as plain strings (categories are re-declared in Part 2 code, since CSV
doesn't retain dtype metadata) — see Part 2's README for encoding details.
