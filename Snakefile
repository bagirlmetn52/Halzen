rule all:
    input:
        "data/processed/wine_clean.csv",
        "results/tables/summary_stats.csv",
        "results/tables/hypothesis_tests.csv",
        "results/figures/fig1_distributions.png",
        "results/figures/fig2_density_model.png",
        "results/figures/fig3_quality_factors.png"

rule preprocess:
    input:
        "data/raw/winequality-data.csv"
    output:
        "data/processed/wine_clean.csv"
    shell:
        "python src/preprocess.py --input {input} --output {output}"

rule analyze:
    input:
        "data/processed/wine_clean.csv"
    output:
        stats="results/tables/summary_stats.csv",
        tests="results/tables/hypothesis_tests.csv"
    shell:
        "python src/analysis.py --input {input} --stats {output.stats} --tests {output.tests}"

rule plot:
    input:
        data="data/processed/wine_clean.csv",
        tests="results/tables/hypothesis_tests.csv"
    output:
        fig1="results/figures/fig1_distributions.png",
        fig2="results/figures/fig2_density_model.png",
        fig3="results/figures/fig3_quality_factors.png"
    shell:
        "python src/plots.py --input {input.data} --tests {input.tests} --out-dir results/figures"