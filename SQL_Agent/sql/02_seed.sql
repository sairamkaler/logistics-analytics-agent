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

-- 2,000 shipments spread across the last ~180 days
-- (the `g * 0` terms correlate each LATERAL with the row, so Postgres
--  re-rolls random() per row instead of computing it once)
INSERT INTO logistics.shipments
    (customer_id, carrier_id, origin_city, dest_city, status,
     weight_kg, freight_cost, booked_at, promised_date, delivered_at)
SELECT
    1 + floor(random() * 50)::int,
    1 + floor(random() * 5)::int,
    o.city,
    d.city,
    s.status,
    round((5 + random() * 995)::numeric, 2),
    round((500 + random() * 49500)::numeric, 2),
    b.booked_at,
    (b.booked_at + interval '5 days')::date,
    CASE WHEN s.status = 'delivered'
         THEN b.booked_at + (interval '1 day' * (2 + floor(random() * 5)))
    END
FROM generate_series(1, 2000) AS g
CROSS JOIN LATERAL (
    SELECT now() - (interval '1 day' * floor(random() * 180 + g * 0)) AS booked_at
) b
CROSS JOIN LATERAL (
    SELECT (ARRAY['booked', 'in_transit', 'delivered', 'delivered', 'delivered',
                  'delayed', 'delayed', 'cancelled'])[1 + floor(random() * 8 + g * 0)::int] AS status
) s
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
