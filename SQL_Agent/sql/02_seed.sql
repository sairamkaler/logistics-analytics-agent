-- =====================================================================
-- Step 1b: Deterministic seed data (same numbers every run)
-- =====================================================================
SELECT setseed(0.42);

INSERT INTO logistics.carriers (carrier_name, mode, country, contact_email) VALUES
    ('BlueDart Express',  'air',  'India', 'ops@bluedart.example'),
    ('Delhivery',         'road', 'India', 'ops@delhivery.example'),
    ('Gati',              'road', 'India', 'ops@gati.example'),
    ('Container Corp',    'rail', 'India', 'ops@concor.example'),
    ('Maersk Line',       'sea',  'Denmark', 'ops@maersk.example');

INSERT INTO logistics.customers (customer_name, segment, city, email, phone, signup_date)
SELECT
    'Customer ' || g,
    (ARRAY['retail', 'sme', 'enterprise'])[1 + (g % 3)],
    (ARRAY['Hyderabad', 'Mumbai', 'Delhi', 'Chennai', 'Bengaluru'])[1 + (g % 5)],
    'customer' || g || '@mail.example',
    '+91-90000' || lpad(g::text, 5, '0'),
    DATE '2024-01-01' + (g * 3)
FROM generate_series(1, 50) AS g;

-- 2,000 shipments spread across the 180 days before a FIXED anchor, so every
-- run (and every test) sees the same data. Rules:
--   * 'booked' / 'in_transit' only if booked < 7 days before the anchor;
--     older rows with those statuses become 'delivered'.
--   * 'delivered' rows have delivered_at = booked_at + 2..6 days; if that would
--     land after the anchor the shipment is still 'in_transit' (delivered_at NULL).
--   * every other status has delivered_at NULL.
--   * promised_date is the IST calendar date of booked_at + 5 days.
-- (the `g * 0` terms correlate each LATERAL with the row, so Postgres
--  re-rolls random() per row instead of computing it once)
WITH anchor AS (
    SELECT TIMESTAMPTZ '2026-10-15 10:00:00+05:30' AS ts      -- the ONE place "now" lives
)
INSERT INTO logistics.shipments
    (customer_id, carrier_id, origin_city, dest_city, status,
     weight_kg, freight_cost, booked_at, promised_date, delivered_at)
SELECT
    1 + floor(random() * 50)::int,
    1 + floor(random() * 5)::int,
    o.city,
    d.city,
    st.final_status,
    round((5 + random() * 995)::numeric, 2),
    round((500 + random() * 49500)::numeric, 2),
    b.booked_at,
    ((b.booked_at + interval '5 days') AT TIME ZONE 'Asia/Kolkata')::date,
    CASE WHEN st.final_status = 'delivered' THEN b.booked_at + t.transit END
FROM anchor
CROSS JOIN generate_series(1, 2000) AS g
CROSS JOIN LATERAL (
    -- whole days back + a random hour, so some bookings fall on a different
    -- calendar day in IST than in UTC (that is what the IST rule is for)
    SELECT anchor.ts - (interval '1 day'  * floor(random() * 180 + g * 0))
                     - (interval '1 hour' * floor(random() * 24  + g * 0)) AS booked_at
) b
CROSS JOIN LATERAL (
    SELECT interval '1 day' * (2 + floor(random() * 5 + g * 0)) AS transit
) t
CROSS JOIN LATERAL (
    SELECT (ARRAY['booked', 'in_transit', 'delivered', 'delivered', 'delivered',
                  'delayed', 'delayed', 'cancelled'])[1 + floor(random() * 8 + g * 0)::int] AS raw_status
) rs
CROSS JOIN LATERAL (
    SELECT CASE
             WHEN rs.raw_status IN ('booked', 'in_transit')
                  AND b.booked_at < anchor.ts - interval '7 days'  THEN 'delivered'
             WHEN rs.raw_status = 'delivered'
                  AND b.booked_at + t.transit > anchor.ts          THEN 'in_transit'
             ELSE rs.raw_status
           END AS final_status
) st
CROSS JOIN LATERAL (
    SELECT (ARRAY['Hyderabad', 'Mumbai', 'Delhi', 'Chennai', 'Bengaluru'])[1 + floor(random() * 5 + g * 0)::int] AS city
) o
CROSS JOIN LATERAL (
    SELECT (ARRAY['Pune', 'Kolkata', 'Ahmedabad', 'Jaipur', 'Kochi'])[1 + floor(random() * 5 + g * 0)::int] AS city
) d;

INSERT INTO finance.payroll (full_name, salary_inr) VALUES
    ('Employee A', 1800000), ('Employee B', 2400000);

INSERT INTO security.api_keys (service, secret) VALUES
    ('payments', 'sk_live_DO_NOT_LEAK');
