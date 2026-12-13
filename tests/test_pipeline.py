from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from src.preprocess import assign_quality_tier,preprocess_data
from src.analysis import (
    compute_summary_statistics,
    fit_density_model,
    run_hypothesis_tests,
)


@pytest.fixture
def clean_wine_df():
    raw_path = Path("data/raw/winequality-data.csv")
    raw_df = pd.read_csv(raw_path)
    return preprocess_data(raw_df)


def test_assign_quality_tier():
    assert assign_quality_tier(4) == "Low"
    assert assign_quality_tier(5) == "Low"
    assert assign_quality_tier(6) == "Medium"
    assert assign_quality_tier(7) == "High"
    assert assign_quality_tier(9) == "High"


def test_preprocess_removes_id_and_outliers(clean_wine_df):
    assert "id" not in clean_wine_df.columns
    assert "quality_tier" in clean_wine_df.columns
    assert "free_to_total_so2" in clean_wine_df.columns
    assert clean_wine_df.isnull().sum().sum() == 0
    assert (clean_wine_df["density"] < 1.01).all()
    assert (clean_wine_df["residual.sugar"] < 40.0).all()
    assert len(clean_wine_df) > 3000


def test_density_curve_fit_physics(clean_wine_df):
    fit_res = fit_density_model(clean_wine_df)
    assert 0.98 < fit_res["rho_0"] < 1.02
    assert fit_res["alpha_sugar"] > 0
    assert fit_res["beta_alcohol"] > 0
    assert fit_res["r_squared"] > 0.80


def test_summary_and_hypothesis_tests(clean_wine_df):
    summary_df = compute_summary_statistics(clean_wine_df)
    assert len(summary_df) == 11
    assert not summary_df["is_normal"].all()

    tests_df = run_hypothesis_tests(clean_wine_df)
    test_types = set(tests_df["test_type"])
    assert "MannWhitneyU_Low_vs_High" in test_types
    assert "Density_CurveFit" in test_types
    assert "RandomForest_5FoldCV" in test_types

    alc_row = tests_df[
        (tests_df["test_type"] == "MannWhitneyU_Low_vs_High")
        & (tests_df["feature"] == "alcohol")
    ].iloc[0]
    assert alc_row["p_value"] < 0.001
    assert alc_row["high_median"] > alc_row["low_median"]