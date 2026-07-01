-- Churn segmentation by payment method x internet service
SELECT
    PaymentMethod,
    InternetService,
    COUNT(*)                                    AS customer_count,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 2)     AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)               AS avg_monthly_charges
FROM customers
GROUP BY PaymentMethod, InternetService
ORDER BY churn_rate_pct DESC;

-- Top 5 customer profiles most associated with churn
-- (SeniorCitizen, Partner, Dependents, tenure_band, Contract combinations),
-- restricted to segments with at least 30 customers for statistical relevance.
SELECT
    SeniorCitizen,
    Partner,
    Dependents,
    tenure_band,
    Contract,
    COUNT(*)                                  AS customer_count,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 2)   AS churn_rate_pct
FROM customers
GROUP BY SeniorCitizen, Partner, Dependents, tenure_band, Contract
HAVING COUNT(*) >= 30
ORDER BY churn_rate_pct DESC
LIMIT 5;
