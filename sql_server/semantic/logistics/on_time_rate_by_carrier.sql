-- name: on_time_rate_by_carrier
-- unit: ratio 0-1
-- description: Share of DELIVERED shipments delivered on or before the promised date (IST calendar day). A ratio between 0 and 1. Shipments not yet delivered and cancelled ones are not counted. One row per carrier.
-- param: start_date date required First booking day included (IST calendar day), e.g. 2026-09-01.
-- param: end_date date required Booking day the window stops BEFORE (exclusive): September 2026 = 2026-09-01 to 2026-10-01.
SELECT c.carrier_name AS carrier,
       ROUND(AVG(CASE WHEN (s.delivered_at AT TIME ZONE 'Asia/Kolkata')::date <= s.promised_date THEN 1.0 ELSE 0 END), 4) AS on_time_rate
FROM logistics.shipments s
JOIN logistics.carriers c ON c.carrier_id = s.carrier_id
WHERE s.booked_at >= ($1::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.booked_at <  ($2::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.status = 'delivered'
GROUP BY 1
ORDER BY on_time_rate DESC NULLS LAST, carrier
