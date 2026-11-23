-- name: late_shipments_by_carrier
-- unit: shipments
-- description: Shipments that missed their promised date: delivered after it, or still undelivered with the promised date before as_of. Excludes cancelled shipments. Ignores the manual 'delayed' status flag, which is not the same as late. One row per carrier.
-- param: start_date date required First booking day included (IST calendar day), e.g. 2026-09-01.
-- param: end_date date required Booking day the window stops BEFORE (exclusive): September 2026 = 2026-09-01 to 2026-10-01.
-- param: as_of date optional Today's date for undelivered shipments. Defaults to today (IST). Only set it if the question names a date.
SELECT c.carrier_name AS carrier,
       COUNT(*) AS late_shipments
FROM logistics.shipments s
JOIN logistics.carriers c ON c.carrier_id = s.carrier_id
WHERE s.booked_at >= ($1::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.booked_at <  ($2::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND ((s.delivered_at IS NOT NULL AND (s.delivered_at AT TIME ZONE 'Asia/Kolkata')::date > s.promised_date)
       OR (s.delivered_at IS NULL AND s.status <> 'cancelled' AND s.promised_date < COALESCE($3::date, (now() AT TIME ZONE 'Asia/Kolkata')::date)))
GROUP BY 1
ORDER BY late_shipments DESC NULLS LAST, carrier
