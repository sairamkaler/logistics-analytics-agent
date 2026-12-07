-- name: freight_revenue
-- unit: INR
-- description: Total freight charged (INR) for shipments booked in the window. Excludes cancelled shipments.
-- param: start_date date optional First booking day included (IST calendar day), e.g. 2026-09-01. Omit both dates for all time.
-- param: end_date date optional Booking day the window stops BEFORE (exclusive): September 2026 = 2026-09-01 to 2026-10-01.
-- param: mode text optional Transport mode of the carrier. values=road,rail,air,sea
-- param: carrier text optional Carrier name, e.g. 'BlueDart Express'.
-- param: segment text optional Customer segment: retail, sme or enterprise. values=retail,sme,enterprise
-- group: carrier c.carrier_name
-- group: mode c.mode
-- group: month to_char(s.booked_at AT TIME ZONE 'Asia/Kolkata', 'YYYY-MM')
SELECT {group_select}SUM(s.freight_cost) AS freight_revenue
FROM logistics.shipments s
JOIN logistics.carriers c ON c.carrier_id = s.carrier_id
JOIN logistics.customers cu ON cu.customer_id = s.customer_id
WHERE ($1::date IS NULL OR s.booked_at >= ($1::date::timestamp AT TIME ZONE 'Asia/Kolkata'))
  AND ($2::date IS NULL OR s.booked_at <  ($2::date::timestamp AT TIME ZONE 'Asia/Kolkata'))
  AND s.status <> 'cancelled'
  AND ($3::text IS NULL OR c.mode = $3::text)
  AND ($4::text IS NULL OR c.carrier_name = $4::text)
  AND ($5::text IS NULL OR cu.segment = $5::text)
{group_by}
