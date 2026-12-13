import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.analysis import density_solution_model,fit_density_model


def set_paper_style():
    sns.set_theme(style="whitegrid",context="paper",font_scale=1.15)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"


def plot_distributions(df,out_path):
    cols = [
        ("alcohol","Alcohol (% vol)"),
        ("volatile.acidity","Volatile Acidity (g/dm³)"),
        ("residual.sugar","Residual Sugar (g/dm³)"),
        ("density","Density (g/cm³)"),
    ]
    fig,axes = plt.subplots(2,2,figsize=(10,7))
    for ax,(col,label) in zip(axes.flat,cols):
        sns.histplot(df[col],kde=True,ax=ax,color="#2b5c8f",bins=30)
        med = df[col].median()
        ax.axvline(med,color="#d95f02",linestyle="--",linewidth=1.5,label=f"Median: {med:.3f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        ax.legend(frameon=True,fontsize=9)

    fig.suptitle("Distributions of Key Physicochemical Properties (n = 3,286)",fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_density_fit(df,out_path):
    fit_res = fit_density_model(df)
    sugar = df["residual.sugar"].to_numpy()
    alcohol = df["alcohol"].to_numpy()
    measured = df["density"].to_numpy()
    predicted = density_solution_model(
        (sugar,alcohol),
        fit_res["rho_0"],
        fit_res["alpha_sugar"],
        fit_res["beta_alcohol"],
    )

    fig,ax = plt.subplots(figsize=(6.5,5.5))
    sc = ax.scatter(measured,predicted,c=alcohol,cmap="viridis",alpha=0.55,s=18,edgecolors="none")
    lims = [min(measured.min(),predicted.min()),max(measured.max(),predicted.max())]
    ax.plot(lims,lims,"r--",linewidth=1.5,label="Ideal fit (y = x)")

    text_str = (
        f"$R^2 = {fit_res['r_squared']:.4f}$\n"
        f"$\\mathrm{{RMSE}} = {fit_res['rmse']:.5f}\\ \\mathrm{{g/cm^3}}$\n"
        f"$\\alpha_{{\\mathrm{{sugar}}}} = {fit_res['alpha_sugar']:.5f}$\n"
        f"$\\beta_{{\\mathrm{{alc}}}} = {fit_res['beta_alcohol']:.5f}$"
    )
    ax.text(
        0.05,0.95,text_str,transform=ax.transAxes,verticalalignment="top",
        bbox=dict(boxstyle="round",facecolor="white",alpha=0.9,edgecolor="gray"),
        fontsize=9.5,
    )

    cbar = fig.colorbar(sc,ax=ax)
    cbar.set_label("Alcohol (% vol)")
    ax.set_xlabel("Measured Density (g/cm³)")
    ax.set_ylabel("Predicted Density from Curve Fit (g/cm³)")
    ax.set_title("Physicochemical Mixture Density Model Fit",fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_quality_factors(df,tests_df,out_path):
    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(11.5,4.8))

    order = ["Low","Medium","High"]
    palette = ["#d95f02","#7570b3","#1b9e77"]
    sns.boxplot(
        data=df,x="quality_tier",y="alcohol",order=order,hue="quality_tier",
        palette=palette,legend=False,ax=ax1,width=0.5
    )
    ax1.set_xlabel("Sensory Quality Tier")
    ax1.set_ylabel("Alcohol (% vol)")
    ax1.set_title("Alcohol Content by Quality Tier",fontweight="bold")

    mw_df = tests_df[tests_df["test_type"] == "MannWhitneyU_Low_vs_High"].copy()
    mw_df = mw_df.sort_values("spearman_r")

    colors = ["#c0392b" if r < 0 else "#27ae60" for r in mw_df["spearman_r"]]

    ax2.barh(mw_df["feature"],mw_df["spearman_r"],color=colors)
    ax2.axvline(0,color="black",linewidth=0.8)
    ax2.set_xlabel("Spearman Rank Correlation (ρ) with Quality")
    ax2.set_title("Monotonic Correlation with Wine Quality",fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate paper figures.")
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--tests",type=Path,required=True)
    parser.add_argument("--out-dir",type=Path,required=True)
    args = parser.parse_args()

    set_paper_style()
    args.out_dir.mkdir(parents=True,exist_ok=True)

    df = pd.read_csv(args.input)
    tests_df = pd.read_csv(args.tests)

    plot_distributions(df,args.out_dir / "fig1_distributions.png")
    plot_density_fit(df,args.out_dir / "fig2_density_model.png")
    plot_quality_factors(df,tests_df,args.out_dir / "fig3_quality_factors.png")
    print(f"Generated 3 figures in {args.out_dir}")


if __name__ == "__main__":
    main()