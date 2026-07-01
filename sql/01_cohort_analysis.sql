-- Cohort analysis by tenure band
-- Assumes `customers` table already has a `tenure_band` column and
-- `Churn` encoded as 0/1 (see src/run_sql.py for table setup).

SELECT
    tenure_band,
    COUNT(*)                                   AS total_customers,
    SUM(Churn)                                 AS churned_customers,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 2)    AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)              AS avg_monthly_charges,
    ROUND(AVG(TotalCharges), 2)                AS avg_total_charges,
    MODE(Contract)                             AS most_common_contract
FROM customers
GROUP BY tenure_band
ORDER BY
    CASE tenure_band
        WHEN '0-12'  THEN 1
        WHEN '13-24' THEN 2
        WHEN '25-36' THEN 3
        WHEN '37-48' THEN 4
        WHEN '49-60' THEN 5
        WHEN '60+'   THEN 6
    END;
