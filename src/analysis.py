import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize,stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold,cross_validate


FEATURES = [
    "fixed.acidity",
    "volatile.acidity",
    "citric.acid",
    "residual.sugar",
    "chlorides",
    "free.sulfur.dioxide",
    "total.sulfur.dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

def compute_summary_statistics(df):

    row = []

    for col in FEATURES:

        series = df[col].to_numpy()

        iqr = np.quantile(series,0.75) - np.quantile(series,0.25)
        w_val ,p_val = stats.shapiro(series)

        row.append({
            "feature": col,
            "mean": np.mean(series),
            "std": np.std(series),
            "min": np.min(series),
            "max": np.max(series),
            "iqr": iqr,
            "shapiro_w": w_val,
            "shapiro_p": p_val,
            "is_normal": p_val > 0.05
        })

    return pd.DataFrame(row)    

def density_solution_model(x_data,rho_0,alpha_sugar,beta_alcohol):
    sugar,alcohol = x_data
    p = rho_0 + alpha_sugar * sugar - beta_alcohol * alcohol
    return p

def fit_density_model(df):
    sugar = df["residual.sugar"].to_numpy()
    alcohol = df["alcohol"].to_numpy()
    density = df["density"].to_numpy()

    popt,pcov = optimize.curve_fit(density_solution_model,(sugar,alcohol),density,p0=[1.000,0.0004,0.001])
    perr = np.sqrt(np.diag(pcov))
    preds = density_solution_model((sugar,alcohol),*popt)

    ss_res = np.sum((density - preds) ** 2)
    ss_tot = np.sum((density - np.mean(density)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot)
    rmse = np.sqrt(np.mean((density - preds) ** 2))

    return {
        "rho_0": popt[0],
        "rho_0_err": perr[0],
        "alpha_sugar": popt[1],
        "alpha_sugar_err": perr[1],
        "beta_alcohol": popt[2],
        "beta_alcohol_err": perr[2],
        "r_squared": r_squared,
        "rmse": rmse,
    }

def evaluate_classification(df):
    X = df[FEATURES].to_numpy()
    y = df["is_high_quality"].to_numpy()

    clf = RandomForestClassifier(n_estimators=200,random_state=42,class_weight="balanced",n_jobs=-1)
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    scores = cross_validate(clf,X,y,cv=cv,scoring=["f1","roc_auc","accuracy"],n_jobs=-1)
    return {
        "cv_f1_mean": float(np.mean(scores["test_f1"])),
        "cv_f1_std": float(np.std(scores["test_f1"],ddof=1)),
        "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
        "cv_roc_auc_std": float(np.std(scores["test_roc_auc"],ddof=1)),
        "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
    }


def run_hypothesis_tests(df):
    low = df[df["quality_tier"] == "Low"]
    high = df[df["quality_tier"] == "High"]

    rows = []
    for col in FEATURES:
        u_stat,p_val = stats.mannwhitneyu(low[col],high[col],alternative="two-sided")
        rho_sp,p_sp = stats.spearmanr(df[col],df["quality"])
        rows.append(
            {
                "test_type": "MannWhitneyU_Low_vs_High",
                "feature": col,
                "low_median": float(low[col].median()),
                "high_median": float(high[col].median()),
                "statistic": float(u_stat),
                "p_value": float(p_val),
                "spearman_r": float(rho_sp),
                "spearman_p": float(p_sp),
            }
        )

    for key,val in fit_density_model(df).items():
        rows.append(
            {
                "test_type": "Density_CurveFit",
                "feature": key,
                "low_median": np.nan,
                "high_median": np.nan,
                "statistic": float(val),
                "p_value": np.nan,
                "spearman_r": np.nan,
                "spearman_p": np.nan,
            }
        )

    for key,val in evaluate_classification(df).items():
        rows.append(
            {
                "test_type": "RandomForest_5FoldCV",
                "feature": key,
                "low_median": np.nan,
                "high_median": np.nan,
                "statistic": float(val),
                "p_value": np.nan,
                "spearman_r": np.nan,
                "spearman_p": np.nan,
            }
        )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Run statistical and ML analysis.")
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--stats",type=Path,required=True)
    parser.add_argument("--tests",type=Path,required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    summary_df = compute_summary_statistics(df)
    tests_df = run_hypothesis_tests(df)

    args.stats.parent.mkdir(parents=True,exist_ok=True)
    args.tests.parent.mkdir(parents=True,exist_ok=True)
    summary_df.to_csv(args.stats,index=False)
    tests_df.to_csv(args.tests,index=False)
    print(f"Saved {args.stats} and {args.tests}")


if __name__ == "__main__":
    main()