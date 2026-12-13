import argparse
from pathlib import Path
import pandas as pd

def assign_quality_tier(score):
    """Categorize the quality score into tiers."""
    if score <= 5:
        return "Low"
    if score == 6:
        return "Medium"
    return "High"

def preprocess_data(df):

    cleaned = df.copy()

    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned = cleaned.dropna().reset_index(drop=True) # we dont have any nan but in case we could have some in the future

    for col in ["density","residual.sugar","free.sulfur.dioxide"]:
        upper_limit = cleaned[col].quantile(0.999)
        cleaned = cleaned[cleaned[col] <= upper_limit]

    cleaned["free_to_total_so2"] = (cleaned["free.sulfur.dioxide"] / cleaned["total.sulfur.dioxide"])
    cleaned["quality_tier"] = cleaned["quality"].apply(assign_quality_tier)
    cleaned["is_high_quality"] = (cleaned["quality"] >= 7).astype(int)

    return cleaned

def main():
    parser = argparse.ArgumentParser(description="Preprocess raw wine quality data.")
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input)
    clean_df = preprocess_data(raw_df)

    args.output.parent.mkdir(parents=True,exist_ok=True)
    clean_df.to_csv(args.output,index=False)
    print(f"Preprocessed {len(raw_df)} -> {len(clean_df)} rows saved to {args.output}")

if __name__ == "__main__":
    main()