-- Q1: Revenue by plan (successful recharges only)
SELECT
    p.plan_name,
    ROUND(SUM(r.amount_inr), 2) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months,
    s.churned
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: Spender ranking within each city (RANK vs DENSE_RANK vs ROW_NUMBER)
WITH city_spend AS (
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_spend
    FROM subscribers s
    INNER JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT
    city,
    subscriber_id,
    total_spend,
    RANK() OVER (PARTITION BY city ORDER BY total_spend DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_spend DESC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_spend DESC, subscriber_id ASC) AS row_num
FROM city_spend
ORDER BY city ASC, total_spend DESC, subscriber_id ASC;

-- Q4: Running total of successful recharges for subscriber TP00010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date ASC, recharge_id ASC
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date ASC, recharge_id ASC;