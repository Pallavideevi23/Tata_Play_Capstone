-- QUERY 1: Revenue by Plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscriber_count
FROM recharges r
JOIN subscribers s ON r.subscriber_id = s.subscriber_id
JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;


-- QUERY 2: Subscribers with No Successful Recharge
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- QUERY 3: Ranking Subscribers by City
WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked AS (
    SELECT
        subscriber_id,
        city,
        total_recharge,
        RANK() OVER (
            PARTITION BY city ORDER BY total_recharge DESC
        ) AS rank_value,
        DENSE_RANK() OVER (
            PARTITION BY city ORDER BY total_recharge DESC
        ) AS dense_rank_value,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC, subscriber_id
        ) AS row_number_value
    FROM subscriber_revenue
)
SELECT *
FROM ranked
ORDER BY city, total_recharge DESC, subscriber_id;


-- QUERY 4: Running Total of Recharges
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
