import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_and_prepare(csv_path: Path) -> pd.DataFrame:
    """Load dataset and convert expected numeric/date columns."""
    df = pd.read_csv(csv_path)

    numeric_cols = [
        "Revenue",
        "Expenses",
        "Profit",
        "Tax",
        "Discounts",
        "Units_Sold",
        "Customer_Rating",
        "Loan_Amount",
        "Interest_Rate",
        "Credit_Score",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    return df


def save_profit_trend(df: pd.DataFrame, out_dir: Path) -> None:
    monthly = (
        df.dropna(subset=["Date"])
        .assign(Month=lambda x: x["Date"].dt.to_period("M").astype(str))
        .groupby("Month", as_index=False)["Profit"]
        .sum()
        .sort_values("Month")
    )

    plt.figure(figsize=(11, 5))
    sns.lineplot(data=monthly, x="Month", y="Profit", marker="o", linewidth=2)
    plt.xticks(rotation=45, ha="right")
    plt.title("Monthly Total Profit")
    plt.xlabel("Month")
    plt.ylabel("Total Profit")
    plt.tight_layout()
    plt.savefig(out_dir / "01_monthly_profit_trend.png", dpi=180)
    plt.close()


def save_profit_by_region_and_department(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    region_profit = df.groupby("Region", as_index=False)["Profit"].mean().sort_values("Profit", ascending=False)
    sns.barplot(data=region_profit, x="Region", y="Profit", hue="Region", legend=False)
    plt.title("Average Profit by Region")
    plt.xlabel("Region")
    plt.ylabel("Average Profit")
    plt.tight_layout()
    plt.savefig(out_dir / "02_avg_profit_by_region.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 5))
    dept_profit = df.groupby("Department", as_index=False)["Profit"].mean().sort_values("Profit", ascending=False)
    sns.barplot(data=dept_profit, x="Department", y="Profit", hue="Department", legend=False)
    plt.title("Average Profit by Department")
    plt.xlabel("Department")
    plt.ylabel("Average Profit")
    plt.tight_layout()
    plt.savefig(out_dir / "03_avg_profit_by_department.png", dpi=180)
    plt.close()


def save_risk_and_payment_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    risk_counts = df["Risk_Level"].value_counts().reset_index()
    risk_counts.columns = ["Risk_Level", "Count"]
    sns.barplot(data=risk_counts, x="Risk_Level", y="Count", hue="Risk_Level", legend=False)
    plt.title("Risk Level Distribution")
    plt.xlabel("Risk Level")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "04_risk_level_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    payment_counts = df["Payment_Mode"].value_counts().reset_index()
    payment_counts.columns = ["Payment_Mode", "Count"]
    sns.barplot(data=payment_counts, x="Payment_Mode", y="Count", hue="Payment_Mode", legend=False)
    plt.title("Payment Mode Distribution")
    plt.xlabel("Payment Mode")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "05_payment_mode_distribution.png", dpi=180)
    plt.close()


def save_relationship_plots(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="Revenue",
        y="Profit",
        hue="Risk_Level",
        alpha=0.7,
    )
    plt.title("Revenue vs Profit by Risk Level")
    plt.xlabel("Revenue")
    plt.ylabel("Profit")
    plt.tight_layout()
    plt.savefig(out_dir / "06_revenue_vs_profit_by_risk.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="Credit_Score",
        y="Interest_Rate",
        hue="Risk_Level",
        alpha=0.7,
    )
    plt.title("Credit Score vs Interest Rate by Risk Level")
    plt.xlabel("Credit Score")
    plt.ylabel("Interest Rate")
    plt.tight_layout()
    plt.savefig(out_dir / "07_credit_score_vs_interest_rate.png", dpi=180)
    plt.close()


def save_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    corr_cols = [
        "Revenue",
        "Expenses",
        "Profit",
        "Tax",
        "Discounts",
        "Units_Sold",
        "Customer_Rating",
        "Loan_Amount",
        "Interest_Rate",
        "Credit_Score",
    ]

    corr = df[corr_cols].corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(out_dir / "08_correlation_heatmap.png", dpi=180)
    plt.close()


def save_profit_by_product_and_segment(df: pd.DataFrame, out_dir: Path) -> None:
    grouped = (
        df.groupby(["Product_Type", "Customer_Segment"], as_index=False)["Profit"]
        .mean()
        .sort_values("Profit", ascending=False)
    )

    plt.figure(figsize=(11, 6))
    sns.barplot(data=grouped, x="Product_Type", y="Profit", hue="Customer_Segment")
    plt.title("Average Profit by Product Type and Customer Segment")
    plt.xlabel("Product Type")
    plt.ylabel("Average Profit")
    plt.legend(title="Customer Segment")
    plt.tight_layout()
    plt.savefig(out_dir / "09_profit_by_product_and_segment.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize finance CSV dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input CSV file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("visualizations"),
        help="Directory to save plot images",
    )
    args = parser.parse_args()

    sns.set_theme(style="whitegrid", context="notebook")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(args.input)

    save_profit_trend(df, args.output_dir)
    save_profit_by_region_and_department(df, args.output_dir)
    save_risk_and_payment_distributions(df, args.output_dir)
    save_relationship_plots(df, args.output_dir)
    save_correlation_heatmap(df, args.output_dir)
    save_profit_by_product_and_segment(df, args.output_dir)

    print(f"Saved visualizations to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
