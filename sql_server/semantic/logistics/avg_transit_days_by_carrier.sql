-- name: avg_transit_days_by_carrier
-- unit: days
-- description: Average days from booking to delivery, for DELIVERED shipments only. One row per carrier.
-- param: start_date date required First booking day included (IST calendar day), e.g. 2026-09-01.
-- param: end_date date required Booking day the window stops BEFORE (exclusive): September 2026 = 2026-09-01 to 2026-10-01.
SELECT c.carrier_name AS carrier,
       ROUND(AVG(EXTRACT(EPOCH FROM s.delivered_at - s.booked_at) / 86400)::numeric, 2) AS avg_transit_days
FROM logistics.shipments s
JOIN logistics.carriers c ON c.carrier_id = s.carrier_id
WHERE s.booked_at >= ($1::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.booked_at <  ($2::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.status = 'delivered'
GROUP BY 1
ORDER BY avg_transit_days DESC NULLS LAST, carrier
