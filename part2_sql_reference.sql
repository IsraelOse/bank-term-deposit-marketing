-- Bank Term Deposit Marketing | Part 2 MySQL extraction reference.
-- Run only after Part 1 has created bank_marketing_raw and bank_marketing_tableau.
USE bank_term_deposit;

-- 1. Verify the original and curated targets remain consistent.
SELECT COUNT(*) AS records,
       COUNT(DISTINCT r.record_id) AS distinct_record_ids,
       SUM(CASE WHEN r.y = 'yes' THEN 1 ELSE 0 END) AS source_subscriptions,
       SUM(c.subscription_flag) AS curated_subscriptions,
       SUM(CASE WHEN (r.y = 'yes' AND c.subscription_flag <> 1)
                  OR (r.y = 'no'  AND c.subscription_flag <> 0)
                THEN 1 ELSE 0 END) AS target_mismatches
FROM bank_marketing_raw r
INNER JOIN bank_marketing_tableau c ON r.record_id = c.record_id;

-- 2. Pre-contact fields only: current call duration/count/day/month/channel excluded.
-- `default` is reserved in SQL; return an unambiguous Python column name.
SELECT r.record_id, r.age, r.job, r.marital, r.education,
       r.`default` AS credit_default, r.balance, r.housing, r.loan,
       r.pdays, r.previous, r.poutcome, c.subscription_flag
FROM bank_marketing_raw r
INNER JOIN bank_marketing_tableau c ON r.record_id = c.record_id
ORDER BY r.record_id;

-- 3. After running the Part 2 notebook, verify published holdout table.
SELECT COUNT(*) AS test_observations,
       COUNT(DISTINCT record_id) AS unique_observation_ids,
       SUM(subscription_flag) AS actual_subscriptions,
       SUM(selected_top_20pct) AS top_20_observations,
       SUM(CASE WHEN selected_top_20pct = 1 THEN subscription_flag ELSE 0 END)
           AS captured_subscribers_at_20pct
FROM bank_marketing_model_test;

SELECT * FROM bank_marketing_model_metrics;
SELECT * FROM bank_marketing_budget_scenarios;
