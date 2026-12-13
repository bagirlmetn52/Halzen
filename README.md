# White Wine Quality Analysis — Team Halzen

This is our capstone project for the Scientific Programming (CSPC) course at UFAZ. In this project, we wanted to see how well laboratory measurements of white wine (like alcohol percentage, residual sugar, acidity, and density) can explain and predict its sensory quality score.

Instead of running scripts one by one manually, we organized the whole analysis into a reproducible pipeline using **Python**, **Snakemake**, and **pytest**.

---

## How Our Workflow Went

When we started working with the raw Vinho Verde white wine dataset (`3,918` rows), we first noticed some duplicate entries and a few extreme outliers that could distort our results. After cleaning the data, we ended up with `3,286` clean wine samples.

Here is how we built the analysis step by step:
1. **Checking Distributions & Hypothesis Testing:** Before picking statistical tests, we ran a Shapiro–Wilk test and saw that none of the chemical features followed a normal distribution ($p < 10^{-20}$). Because of this, we used non-parametric methods (Mann–Whitney $U$ tests and Spearman correlation) to compare low-quality wines ($\le 5$) with high-quality wines ($\ge 7$). Alcohol ($\rho = +0.481$), density ($\rho = -0.387$), and chlorides ($\rho = -0.334$) turned out to be the strongest factors.
2. **Physical Density Model:** Density had a strong negative correlation with quality, so we wanted to verify if that is simply due to the physics of the liquid mixture. Using `scipy.optimize.curve_fit`, we modeled density as a linear combination of residual sugar and ethanol content. The fit gave $R^2 = 0.915$, confirming that higher alcohol and lower sugar directly explain the drop in density.
3. **Machine Learning Classification:** Next, we trained a balanced Random Forest classifier (200 trees) using 5-fold stratified cross-validation to separate high-quality wines from the rest. It reached a mean **ROC-AUC of 0.851** and **82.7% accuracy**.
4. **Automation & Testing:** Finally, we connected all scripts through a `Snakefile` so everything runs automatically in order, and wrote 4 unit tests in `pytest` to make sure data filtering, quality labels, and physical equation signs never break.

---

## Team Halzen — Who Did What

We split the tasks across our 6 team members so everyone owned a clear part of the pipeline:

* **Matin Baghirli** — Planned and designed the overall project structure, set up the Snakemake workflow, and contributed across all parts of the codebase (statistical tests, curve fitting, and machine learning).
* **Emil Ganbarli** — Built the data cleaning and preprocessing script (`src/preprocess.py`), handling duplicate removal, outlier filtering, and quality tier grouping.
* **Sultan Karimli** — Created the visualization script (`src/plots.py`) and designed the three main figures for distributions, density model fit, and feature importance.
* **Rufat Khalilzada & Nigar Zeynalova** — Wrote and ran the automated unit tests (`tests/test_pipeline.py`) using `pytest` to validate the data cleaning rules and statistical outputs.
* **Fattah Deniz** — Worked alongside Matin on writing, formatting, and compiling the final scientific report in LaTeX (`latex/latex.tex`).

---

## Project Structure

```text
project_cspc/
├── data/
│   └── winequality-data.csv      # Raw dataset (3,918 samples)
├── src/
│   ├── preprocess.py             # Data cleaning and feature grouping
│   ├── analysis.py               # Statistical tests, density fit, and Random Forest
│   └── plots.py                  # Generates the 3 figures
├── tests/
│   └── test_pipeline.py          # 4 pytest unit tests
├── results/
│   ├── tables/                   # Saved CSV statistical summaries
│   └── figures/                  # Output PNG plots
├── latex/
│   ├── latex.tex                 # LaTeX source code of the report
│   └── latex.pdf                 # Compiled final report
├── Snakefile                     # Snakemake automation rules
├── environment.yml               # Conda environment (Python 3.11)
└── README.md