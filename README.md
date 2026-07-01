# Customer Churn and Revenue Analytics

## Overview

A 26.54% churn rate is not just a retention problem, it is a revenue problem: this analysis puts a dollar figure on it, showing that $45,034 in monthly recurring revenue sits with customers who are statistically the most likely to leave in the next few months. I built this pipeline to trace that number from raw data through SQL segmentation, survival analysis, and a predictive model, so the finding rests on more than one method.

## Dataset

Telco Customer Churn (IBM/Kaggle), 7,043 customers and 21 features. The columns cover customer demographics (gender, senior citizen status, partner, dependents), account details (tenure, contract type, payment method, paperless billing), subscribed services (phone, internet, online security, tech support, streaming), and billing (monthly charges, total charges). The target is `Churn` (Yes/No).

## Analysis Pipeline

1. **SQL cohort analysis** (DuckDB): churn rate falls from 47.4% in the first 12 months of tenure to 6.6% at 60+ months. Tenure is the single strongest signal for retention risk.
2. **SQL revenue metrics**: month-to-month customers with under 12 months tenure represent $45,034 in monthly recurring revenue that is actively at risk.
3. **Survival analysis** (lifelines): month-to-month customers have a median survival time of 35 months, while one-year and two-year contract holders never cross the 50% churn mark within the observed data. A log-rank test confirms the three curves differ significantly (p < 0.0001).
4. **XGBoost + SHAP**: the model reaches an AUC-ROC of 0.84, and SHAP identifies contract type and tenure as the top two drivers of churn, matching what the SQL and survival analysis already showed.

## Key Results

Revenue by contract type (from `results/02_revenue_metrics_query1.csv`):

| Contract | Customers | Churn Rate | ARPU (monthly) | Estimated MRR | Avg LTV (churned) | Median Tenure |
|---|---|---|---|---|---|---|
| Month-to-month | 3,875 | 42.71% | $66.40 | $136,447.05 | $1,164.46 | 12.0 mo |
| One year | 1,473 | 11.27% | $65.05 | $81,698.15 | $4,066.21 | 44.0 mo |
| Two year | 1,695 | 2.83% | $60.77 | $98,840.55 | $5,432.36 | 64.0 mo |

The highest-risk customer profile I found (`results/03_churn_segments_query2.csv`) is senior citizens with a partner, no dependents, in their first year of tenure, on a month-to-month contract: 69.14% churn rate (81 customers). Separately, when segmenting by payment method and internet service, Electronic check customers on Fiber optic internet churn at 53.23%, the worst combination on that dimension. These are two distinct segmentations, not one combined profile, since the dataset does not support fiber optic and household demographics in the same top-5 query without dropping below the 30-customer threshold.

## What the Model Tells Us That SQL Cannot

SQL segmentation tells me the churn rate within a group, but it cannot isolate how much any single factor matters once everything else is held constant. A senior citizen on a month-to-month contract might churn more because of the contract, the demographic, or some interaction between the two, and a GROUP BY cannot separate those effects.

SHAP values solve this by quantifying the marginal contribution of each feature to each individual prediction, holding the other features fixed. That is why SHAP can tell me tenure matters even after accounting for contract type, monthly charges, and everything else in the model, something no SQL aggregation can do on its own.

What makes me trust both results more is that they agree. The SQL cohort analysis flagged tenure and contract type as the biggest levers, and SHAP independently ranked the same two features at the top of the model's feature importance. When two different methods converge on the same answer, that is a sign the finding is real and not an artifact of how one particular analysis was set up.

## Business Recommendations

1. **Target the $45,034 MRR at risk directly.** The 917 month-to-month customers with under 12 months of tenure are the clearest, most quantifiable retention target. A contract upgrade offer (discounted one-year or two-year rate) aimed at this exact group should be the first campaign, since it is the segment where survival drops fastest.
2. **Move online security and tech support upsell into the first 12 months.** Both `OnlineSecurity_No` and `TechSupport_No` rank in the model's top 7 churn drivers, and this is also the window where churn is highest. Bundling these services into onboarding, rather than offering them later, could blunt churn before it happens.
3. **Build a proactive outreach list for the highest-risk demographic profile.** Senior citizens with a partner, no dependents, on a month-to-month contract in their first year churn at 69.14%, more than double the overall rate. This is a small enough group to handle with direct account management rather than a mass campaign.

## How to Run

```bash
source venv/bin/activate

# 1. SQL analysis (cohort, revenue, segments)
python src/run_sql.py

# 2. Survival analysis
python src/survival_analysis.py

# 3. XGBoost model + SHAP
python src/churn_model.py

# 4. Executive dashboard
python src/plot.py
```

## Limitations

- The dataset is from a fictional telco used for teaching and benchmarking, not a real company, so the absolute dollar figures are illustrative rather than actual business numbers.
- `TotalCharges` is used as a proxy for realized lifetime value, but it has no discount rate applied and does not account for cost to serve, so it overstates true LTV.
- Class imbalance is handled with `scale_pos_weight`, which improves recall on churners but means the model's predicted probabilities are not calibrated and should not be read as literal churn probabilities.
- The model has no time-series structure. It predicts churn risk at a single point in time based on a customer's current attributes, not the probability of churning in the next 30, 60, or 90 days.

## Tech Stack

Python, DuckDB, XGBoost, SHAP, lifelines, pandas, matplotlib, seaborn
