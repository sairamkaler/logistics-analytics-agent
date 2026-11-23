-- name: freight_revenue_by_month
-- unit: INR
-- description: Total freight charged (INR) for shipments booked in the window. Excludes cancelled shipments. One row per month.
-- param: start_date date required First booking day included (IST calendar day), e.g. 2026-09-01.
-- param: end_date date required Booking day the window stops BEFORE (exclusive): September 2026 = 2026-09-01 to 2026-10-01.
SELECT date_trunc('month', s.booked_at AT TIME ZONE 'Asia/Kolkata')::date AS month,
       SUM(s.freight_cost) AS freight_revenue
FROM logistics.shipments s
WHERE s.booked_at >= ($1::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.booked_at <  ($2::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.status <> 'cancelled'
GROUP BY 1
ORDER BY month ASC
