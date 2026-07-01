-- Revenue metrics by contract type
-- Assumes `customers` table has Churn encoded as 0/1.

SELECT
    Contract,
    COUNT(*)                                                       AS customer_count,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 2)                        AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)                                  AS arpu_monthly_charges,
    ROUND(SUM(CASE WHEN Churn = 0 THEN MonthlyCharges ELSE 0 END), 2) AS estimated_mrr,
    ROUND(AVG(CASE WHEN Churn = 1 THEN TotalCharges END), 2)       AS avg_ltv_churned_customers,
    MEDIAN(tenure)                                                 AS median_tenure_months
FROM customers
GROUP BY Contract
ORDER BY Contract;

-- MRR at risk: recurring revenue from currently active, month-to-month
-- customers with less than 12 months tenure (the highest churn-risk segment).
SELECT
    COUNT(*)                       AS at_risk_customer_count,
    ROUND(SUM(MonthlyCharges), 2)  AS mrr_at_risk
FROM customers
WHERE Contract = 'Month-to-month'
  AND tenure < 12
  AND Churn = 0;
