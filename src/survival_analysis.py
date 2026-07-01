from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CONTRACT_GROUPS = ["Month-to-month", "One year", "Two year"]
COLORS = {"Month-to-month": "tab:red", "One year": "tab:orange", "Two year": "tab:green"}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def main() -> None:
    df = load_data()

    fig, ax = plt.subplots(figsize=(10, 7))
    median_survival = {}

    for group in CONTRACT_GROUPS:
        mask = df["Contract"] == group
        kmf = KaplanMeierFitter(label=group)
        kmf.fit(
            durations=df.loc[mask, "tenure"],
            event_observed=df.loc[mask, "Churn"],
        )
        kmf.plot_survival_function(ax=ax, ci_show=True, color=COLORS[group])

        median = kmf.median_survival_time_
        median_survival[group] = median

        if pd.notna(median) and np.isfinite(median):
            ax.axvline(median, color=COLORS[group], linestyle="--", alpha=0.4)
            ax.annotate(
                f"{group} median: {median:.0f}mo",
                xy=(median, 0.5),
                xytext=(median + 2, 0.5 + 0.05 * (CONTRACT_GROUPS.index(group) - 1)),
                fontsize=9,
                color=COLORS[group],
            )

    ax.set_title("Kaplan-Meier Survival Curves by Contract Type (95% CI)")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Survival probability (fraction not churned)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = RESULTS_DIR / "survival_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Log-rank test across all three groups
    results = multivariate_logrank_test(
        event_durations=df["tenure"],
        groups=df["Contract"],
        event_observed=df["Churn"],
    )

    print("=" * 60)
    print("MEDIAN SURVIVAL TIME BY CONTRACT TYPE")
    print("=" * 60)
    for group in CONTRACT_GROUPS:
        median = median_survival[group]
        if pd.notna(median) and np.isfinite(median):
            label = f"{median:.1f} months"
        else:
            label = "not reached (>50% still active at max observed tenure)"
        print(f"{group}: {label}")

    print("\n" + "=" * 60)
    print("LOG-RANK TEST (three-group comparison)")
    print("=" * 60)
    print(f"Test statistic: {results.test_statistic:.4f}")
    print(f"p-value: {results.p_value:.4e}")
    if results.p_value < 0.05:
        print("Result: statistically significant difference between survival curves (p < 0.05)")
    else:
        print("Result: no statistically significant difference between survival curves (p >= 0.05)")

    print(f"\n[chart saved to {out_path.relative_to(ROOT)}]")


if __name__ == "__main__":
    main()
