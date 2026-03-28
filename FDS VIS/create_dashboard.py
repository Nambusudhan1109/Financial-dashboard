import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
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


def create_matplotlib_dashboard(df: pd.DataFrame, out_dir: Path) -> None:
    """Create a multi-panel matplotlib dashboard."""
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

    # 1. Monthly Profit Trend
    ax1 = fig.add_subplot(gs[0, :2])
    monthly = (
        df.dropna(subset=["Date"])
        .assign(Month=lambda x: x["Date"].dt.to_period("M").astype(str))
        .groupby("Month", as_index=False)["Profit"]
        .sum()
        .sort_values("Month")
    )
    ax1.plot(monthly["Month"], monthly["Profit"], marker="o", linewidth=2, color="steelblue")
    ax1.set_title("Monthly Total Profit", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Total Profit")
    ax1.tick_params(axis="x", rotation=45)

    # 2. Risk Level Distribution
    ax2 = fig.add_subplot(gs[0, 2])
    risk_counts = df["Risk_Level"].value_counts()
    colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    ax2.pie(risk_counts, labels=risk_counts.index, autopct="%1.1f%%", colors=colors, startangle=90)
    ax2.set_title("Risk Level Distribution", fontsize=14, fontweight="bold")

    # 3. Profit by Region
    ax3 = fig.add_subplot(gs[1, 0])
    region_profit = df.groupby("Region", as_index=False)["Profit"].mean().sort_values("Profit", ascending=False)
    sns.barplot(data=region_profit, x="Region", y="Profit", ax=ax3, palette="Set2")
    ax3.set_title("Average Profit by Region", fontsize=14, fontweight="bold")
    ax3.tick_params(axis="x", rotation=45)

    # 4. Profit by Department
    ax4 = fig.add_subplot(gs[1, 1])
    dept_profit = df.groupby("Department", as_index=False)["Profit"].mean().sort_values("Profit", ascending=False)
    sns.barplot(data=dept_profit, x="Department", y="Profit", ax=ax4, palette="Set1")
    ax4.set_title("Average Profit by Department", fontsize=14, fontweight="bold")
    ax4.tick_params(axis="x", rotation=45)

    # 5. Payment Mode Distribution
    ax5 = fig.add_subplot(gs[1, 2])
    payment_counts = df["Payment_Mode"].value_counts()
    ax5.barh(payment_counts.index, payment_counts.values, color="coral")
    ax5.set_title("Payment Mode Distribution", fontsize=14, fontweight="bold")

    # 6. Revenue vs Profit
    ax6 = fig.add_subplot(gs[2, 0])
    scatter = ax6.scatter(df["Revenue"], df["Profit"], c=df["Profit"], cmap="viridis", alpha=0.6, s=40)
    ax6.set_title("Revenue vs Profit", fontsize=14, fontweight="bold")
    ax6.set_xlabel("Revenue")
    ax6.set_ylabel("Profit")
    plt.colorbar(scatter, ax=ax6, label="Profit")

    # 7. Credit Score vs Interest Rate
    ax7 = fig.add_subplot(gs[2, 1])
    scatter2 = ax7.scatter(df["Credit_Score"], df["Interest_Rate"], c=df["Interest_Rate"], cmap="cool", alpha=0.6, s=40)
    ax7.set_title("Credit Score vs Interest Rate", fontsize=14, fontweight="bold")
    ax7.set_xlabel("Credit Score")
    ax7.set_ylabel("Interest Rate")
    plt.colorbar(scatter2, ax=ax7, label="Interest Rate")

    # 8. Customer Rating Distribution
    ax8 = fig.add_subplot(gs[2, 2])
    rating_counts = df["Customer_Rating"].value_counts().sort_index()
    ax8.bar(rating_counts.index, rating_counts.values, color="lightblue", edgecolor="navy")
    ax8.set_title("Customer Rating Distribution", fontsize=14, fontweight="bold")
    ax8.set_xlabel("Rating")
    ax8.set_ylabel("Count")

    plt.suptitle("Finance Dataset Dashboard", fontsize=18, fontweight="bold", y=0.995)
    plt.savefig(out_dir / "dashboard.png", dpi=180, bbox_inches="tight")
    print("Saved: dashboard.png")
    plt.close()


def create_plotly_dashboard(df: pd.DataFrame, out_dir: Path) -> None:
    """Create an interactive plotly HTML dashboard."""
    fig = make_subplots(
        rows=3,
        cols=3,
        subplot_titles=(
            "Monthly Total Profit",
            "Risk Level Distribution",
            "Payment Mode Distribution",
            "Average Profit by Region",
            "Average Profit by Department",
            "Customer Rating Distribution",
            "Revenue vs Profit",
            "Credit Score vs Interest Rate",
            "Expenses Distribution",
        ),
        specs=[
            [{"secondary_y": False}, {"type": "pie"}, {"type": "pie"}],
            [{"secondary_y": False}, {"secondary_y": False}, {"type": "bar"}],
            [{"secondary_y": False}, {"secondary_y": False}, {"type": "histogram"}],
        ],
    )

    # 1. Monthly Profit Trend
    monthly = (
        df.dropna(subset=["Date"])
        .assign(Month=lambda x: x["Date"].dt.to_period("M").astype(str))
        .groupby("Month", as_index=False)["Profit"]
        .sum()
        .sort_values("Month")
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["Month"],
            y=monthly["Profit"],
            mode="lines+markers",
            name="Monthly Profit",
            line=dict(color="steelblue", width=3),
        ),
        row=1,
        col=1,
    )

    # 2. Risk Level Distribution
    risk_counts = df["Risk_Level"].value_counts()
    fig.add_trace(
        go.Pie(labels=risk_counts.index, values=risk_counts.values, name="Risk Level"),
        row=1,
        col=2,
    )

    # 3. Payment Mode Distribution
    payment_counts = df["Payment_Mode"].value_counts()
    fig.add_trace(
        go.Pie(labels=payment_counts.index, values=payment_counts.values, name="Payment Mode"),
        row=1,
        col=3,
    )

    # 4. Profit by Region
    region_profit = df.groupby("Region", as_index=False)["Profit"].mean().sort_values("Profit", ascending=False)
    fig.add_trace(
        go.Bar(x=region_profit["Region"], y=region_profit["Profit"], name="Profit by Region", marker_color="lightblue"),
        row=2,
        col=1,
    )

    # 5. Profit by Department
    dept_profit = df.groupby("Department", as_index=False)["Profit"].mean().sort_values("Profit", ascending=False)
    fig.add_trace(
        go.Bar(
            x=dept_profit["Department"], y=dept_profit["Profit"], name="Profit by Department", marker_color="lightcoral"
        ),
        row=2,
        col=2,
    )

    # 6. Customer Rating Distribution
    rating_counts = df["Customer_Rating"].value_counts().sort_index()
    fig.add_trace(
        go.Bar(x=rating_counts.index, y=rating_counts.values, name="Customer Ratings", marker_color="lightyellow"),
        row=2,
        col=3,
    )

    # 7. Revenue vs Profit
    fig.add_trace(
        go.Scatter(
            x=df["Revenue"],
            y=df["Profit"],
            mode="markers",
            name="Revenue vs Profit",
            marker=dict(color=df["Profit"], colorscale="Viridis", size=5, showscale=False),
        ),
        row=3,
        col=1,
    )

    # 8. Credit Score vs Interest Rate
    fig.add_trace(
        go.Scatter(
            x=df["Credit_Score"],
            y=df["Interest_Rate"],
            mode="markers",
            name="Credit vs Interest",
            marker=dict(color=df["Interest_Rate"], colorscale="Blues", size=5, showscale=False),
        ),
        row=3,
        col=2,
    )

    # 9. Expenses Distribution
    fig.add_trace(
        go.Histogram(x=df["Expenses"], name="Expenses Distribution", marker_color="steelblue", nbinsx=30),
        row=3,
        col=3,
    )

    # Update layout
    fig.update_xaxes(title_text="Month", row=1, col=1)
    fig.update_yaxes(title_text="Total Profit", row=1, col=1)
    fig.update_xaxes(title_text="Region", row=2, col=1)
    fig.update_yaxes(title_text="Average Profit", row=2, col=1)
    fig.update_xaxes(title_text="Department", row=2, col=2)
    fig.update_yaxes(title_text="Average Profit", row=2, col=2)
    fig.update_xaxes(title_text="Revenue", row=3, col=1)
    fig.update_yaxes(title_text="Profit", row=3, col=1)
    fig.update_xaxes(title_text="Credit Score", row=3, col=2)
    fig.update_yaxes(title_text="Interest Rate", row=3, col=2)

    fig.update_layout(
        title_text="Finance Dataset Interactive Dashboard",
        showlegend=False,
        height=1200,
        width=1800,
    )

    fig.write_html(out_dir / "dashboard_interactive.html")
    print("Saved: dashboard_interactive.html")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create finance dataset dashboards.")
    parser.add_argument("--input", type=Path, required=True, help="Path to input CSV file")
    parser.add_argument("--output-dir", type=Path, default=Path("dashboards"), help="Directory to save dashboards")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(args.input)

    print("Creating matplotlib dashboard...")
    create_matplotlib_dashboard(df, args.output_dir)

    print("Creating plotly interactive dashboard...")
    create_plotly_dashboard(df, args.output_dir)

    print(f"\n✓ Dashboards saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
