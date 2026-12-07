-- name: late_shipments
-- unit: shipments
-- description: Shipments that missed their promised date: delivered after it, or still undelivered with the promised date before as_of. Excludes cancelled shipments. Ignores the manual 'delayed' status flag, which is not the same as late.
-- param: start_date date optional First booking day included (IST calendar day), e.g. 2026-09-01. Omit both dates for all time.
-- param: end_date date optional Booking day the window stops BEFORE (exclusive): September 2026 = 2026-09-01 to 2026-10-01.
-- param: as_of date optional Today's date for undelivered shipments. Defaults to today (IST). Only set it if the question names a date.
-- param: mode text optional Transport mode of the carrier. values=road,rail,air,sea
-- param: carrier text optional Carrier name, e.g. 'BlueDart Express'.
-- param: segment text optional Customer segment: retail, sme or enterprise. values=retail,sme,enterprise
-- group: carrier c.carrier_name
SELECT {group_select}COUNT(*) AS late_shipments
FROM logistics.shipments s
JOIN logistics.carriers c ON c.carrier_id = s.carrier_id
JOIN logistics.customers cu ON cu.customer_id = s.customer_id
WHERE ($1::date IS NULL OR s.booked_at >= ($1::date::timestamp AT TIME ZONE 'Asia/Kolkata'))
  AND ($2::date IS NULL OR s.booked_at <  ($2::date::timestamp AT TIME ZONE 'Asia/Kolkata'))
  AND ((s.delivered_at IS NOT NULL AND (s.delivered_at AT TIME ZONE 'Asia/Kolkata')::date > s.promised_date)
       OR (s.delivered_at IS NULL AND s.status <> 'cancelled' AND s.promised_date < COALESCE($3::date, (now() AT TIME ZONE 'Asia/Kolkata')::date)))
  AND ($4::text IS NULL OR c.mode = $4::text)
  AND ($5::text IS NULL OR c.carrier_name = $5::text)
  AND ($6::text IS NULL OR cu.segment = $6::text)
{group_by}
