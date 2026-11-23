-- name: cancelled_shipments_by_mode
-- unit: shipments
-- description: Number of shipments booked in the window that are now cancelled. One row per mode.
-- param: start_date date required First booking day included (IST calendar day), e.g. 2026-09-01.
-- param: end_date date required Booking day the window stops BEFORE (exclusive): September 2026 = 2026-09-01 to 2026-10-01.
SELECT c.mode AS mode,
       COUNT(*) AS cancelled_shipments
FROM logistics.shipments s
JOIN logistics.carriers c ON c.carrier_id = s.carrier_id
WHERE s.booked_at >= ($1::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.booked_at <  ($2::date::timestamp AT TIME ZONE 'Asia/Kolkata')
  AND s.status = 'cancelled'
GROUP BY 1
ORDER BY cancelled_shipments DESC NULLS LAST, mode
