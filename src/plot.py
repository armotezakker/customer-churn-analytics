from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
RESULTS_DIR = ROOT / "results"

TENURE_ORDER = ["0-12", "13-24", "25-36", "37-48", "49-60", "60+"]
CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]


def load_raw_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def panel_cohort_churn(ax: plt.Axes) -> None:
    df = pd.read_csv(RESULTS_DIR / "01_cohort_analysis.csv")
    df["tenure_band"] = pd.Categorical(df["tenure_band"], categories=TENURE_ORDER, ordered=True)
    df = df.sort_values("tenure_band")

    # Red (high churn) -> green (low churn)
    cmap = sns.color_palette("RdYlGn_r", as_cmap=True)
    norm = plt.Normalize(df["churn_rate_pct"].min(), df["churn_rate_pct"].max())
    colors = [cmap(norm(v)) for v in df["churn_rate_pct"]]

    bars = ax.bar(df["tenure_band"].astype(str), df["churn_rate_pct"], color=colors)
    for bar, value in zip(bars, df["churn_rate_pct"]):
        ax.annotate(
            f"{value:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Churn Rate Drops Sharply With Tenure", fontsize=13, fontweight="bold")
    ax.set_xlabel("Tenure band (months)")
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, df["churn_rate_pct"].max() * 1.2)


def panel_mrr_by_contract(ax: plt.Axes) -> None:
    df = pd.read_csv(RESULTS_DIR / "02_revenue_metrics_query1.csv")
    df["Contract"] = pd.Categorical(df["Contract"], categories=CONTRACT_ORDER, ordered=True)
    df = df.sort_values("Contract")

    colors = ["#d62728" if c == "Month-to-month" else "#1b9e8f" for c in df["Contract"]]
    bars = ax.barh(df["Contract"].astype(str), df["estimated_mrr"], color=colors)

    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.annotate(
            f"${row['estimated_mrr']:,.0f}  |  churn {row['churn_rate_pct']:.1f}%",
            xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title(
        "Month-to-Month: 55% of Customers, 42.7% Churn Rate",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Estimated MRR ($, active customers)")
    ax.set_xlim(0, df["estimated_mrr"].max() * 1.35)
    ax.invert_yaxis()

    ax.text(
        0.98,
        0.03,
        "MRR at Risk: $45,034/month\n(917 month-to-month customers,\ntenure < 12 months)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff3cd", edgecolor="#d62728"),
    )


def panel_survival(ax: plt.Axes) -> None:
    df = load_raw_data()
    colors = {"Month-to-month": "#d62728", "One year": "#ff9f1c", "Two year": "#1b9e8f"}

    for group in CONTRACT_ORDER:
        mask = df["Contract"] == group
        kmf = KaplanMeierFitter(label=group)
        kmf.fit(durations=df.loc[mask, "tenure"], event_observed=df.loc[mask, "Churn"])
        kmf.plot_survival_function(ax=ax, ci_show=False, color=colors[group], linewidth=2)

    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
    ax.axvline(35, color=colors["Month-to-month"], linestyle="--", alpha=0.5)
    ax.annotate(
        "Median: 35 months",
        xy=(35, 0.5),
        xytext=(38, 0.58),
        fontsize=9,
        color=colors["Month-to-month"],
        fontweight="bold",
    )

    ax.set_title("Survival by Contract Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Survival probability")
    ax.legend(loc="lower left", fontsize=9)


def panel_shap_importance(ax: plt.Axes) -> None:
    df = pd.read_csv(RESULTS_DIR / "shap_feature_importance.csv").head(8)
    df = df.sort_values("mean_abs_shap")

    colors = ["#1b9e8f"] * 3 + ["#9e9e9e"] * (len(df) - 3)
    # top 3 by importance are the last 3 rows after ascending sort
    colors = ["#9e9e9e"] * (len(df) - 3) + ["#1b9e8f"] * 3

    ax.barh(df["feature"], df["mean_abs_shap"], color=colors)
    ax.set_title("What Drives Churn: Model Feature Importance", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")


def main() -> None:
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)

    panel_cohort_churn(axes[0, 0])
    panel_mrr_by_contract(axes[0, 1])
    panel_survival(axes[1, 0])
    panel_shap_importance(axes[1, 1])

    fig.suptitle("Customer Churn & Revenue Analytics — Executive Summary", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = RESULTS_DIR / "churn_dashboard.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[dashboard saved to {out_path.relative_to(ROOT)}]")


if __name__ == "__main__":
    main()
