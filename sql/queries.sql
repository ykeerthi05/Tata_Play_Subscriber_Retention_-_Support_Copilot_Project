# QUERY 1  revenue by plan.

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_revenue,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count
FROM recharges AS r
INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

# QUERY 2 subscribers who never successfully recharged

SELECT
    COUNT(*) AS total_subscribers,
    SUM(
        CASE
            WHEN s.tenure_months = 0 THEN 1
            ELSE 0
        END
    ) AS zero_tenure_subscribers
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;

# QUERY 3 ranking within a city

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),

ranked AS (
    SELECT
        subscriber_id,
        city,
        total,

        RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS city_rank,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS dense_rank,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total DESC, subscriber_id
        ) AS row_num

    FROM subscriber_totals
)

SELECT
    *,
    SUM(
        CASE WHEN city_rank = 1 THEN 1 ELSE 0 END
    ) OVER (
        PARTITION BY city
    ) AS rank_1_count,

    SUM(
        CASE WHEN row_num = 1 THEN 1 ELSE 0 END
    ) OVER (
        PARTITION BY city
    ) AS row_number_1_count

FROM ranked
ORDER BY city, row_num;

# QUERY 4 Running total for subscriber TP00010

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total

FROM recharges
WHERE subscriber_id = 'TP00010'
    AND status = 'success'
ORDER BY recharge_date, recharge_id;


