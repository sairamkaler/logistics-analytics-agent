-- name: on_time_rate
-- unit: ratio 0-1
-- description: Share of DELIVERED shipments delivered on or before the promised date (IST calendar day). A ratio between 0 and 1. Shipments not yet delivered and cancelled ones are not counted.
-- param: start_date date optional First booking day included (IST calendar day), e.g. 2026-09-01. Omit both dates for all time.
-- param: end_date date optional Booking day the window stops BEFORE (exclusive): September 2026 = 2026-09-01 to 2026-10-01.
-- param: mode text optional Transport mode of the carrier. values=road,rail,air,sea
-- param: carrier text optional Carrier name, e.g. 'BlueDart Express'.
-- param: segment text optional Customer segment: retail, sme or enterprise. values=retail,sme,enterprise
-- group: carrier c.carrier_name
SELECT {group_select}ROUND(AVG(CASE WHEN (s.delivered_at AT TIME ZONE 'Asia/Kolkata')::date <= s.promised_date THEN 1.0 ELSE 0 END), 4) AS on_time_rate
FROM logistics.shipments s
JOIN logistics.carriers c ON c.carrier_id = s.carrier_id
JOIN logistics.customers cu ON cu.customer_id = s.customer_id
WHERE ($1::date IS NULL OR s.booked_at >= ($1::date::timestamp AT TIME ZONE 'Asia/Kolkata'))
  AND ($2::date IS NULL OR s.booked_at <  ($2::date::timestamp AT TIME ZONE 'Asia/Kolkata'))
  AND s.status = 'delivered'
  AND ($3::text IS NULL OR c.mode = $3::text)
  AND ($4::text IS NULL OR c.carrier_name = $4::text)
  AND ($5::text IS NULL OR cu.segment = $5::text)
{group_by}
