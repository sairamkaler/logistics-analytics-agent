-- =====================================================================
-- Step 1a: Test database schema for the SQL MCP server
-- Run as a superuser / DB owner (e.g. postgres), NOT as the agent role.
--
-- Contains:
--   logistics.*  -> tables the agent IS allowed to query
--   finance.*    -> tables the agent must NEVER see (tests the allowlist)
--   security.*   -> tables the agent must NEVER see
-- =====================================================================

DROP SCHEMA IF EXISTS logistics CASCADE;
DROP SCHEMA IF EXISTS finance   CASCADE;
DROP SCHEMA IF EXISTS security  CASCADE;

CREATE SCHEMA logistics;
CREATE SCHEMA finance;
CREATE SCHEMA security;

-- ---------------------------------------------------------------------
-- logistics: allowed
-- ---------------------------------------------------------------------
CREATE TABLE logistics.carriers (
    carrier_id     SERIAL PRIMARY KEY,
    carrier_name   VARCHAR(100) NOT NULL,
    mode           VARCHAR(20)  NOT NULL CHECK (mode IN ('road', 'rail', 'air', 'sea')),
    country        VARCHAR(50)  NOT NULL,
    contact_email  VARCHAR(150)            -- PII-ish: will NOT be granted
);

CREATE TABLE logistics.customers (
    customer_id    SERIAL PRIMARY KEY,
    customer_name  VARCHAR(100) NOT NULL,
    segment        VARCHAR(20)  NOT NULL CHECK (segment IN ('retail', 'sme', 'enterprise')),
    city           VARCHAR(50)  NOT NULL,
    email          VARCHAR(150),           -- PII: will NOT be granted
    phone          VARCHAR(20),            -- PII: will NOT be granted
    signup_date    DATE         NOT NULL
);

CREATE TABLE logistics.shipments (
    shipment_id     SERIAL PRIMARY KEY,
    customer_id     INT NOT NULL REFERENCES logistics.customers(customer_id),
    carrier_id      INT NOT NULL REFERENCES logistics.carriers(carrier_id),
    origin_city     VARCHAR(50) NOT NULL,
    dest_city       VARCHAR(50) NOT NULL,
    status          VARCHAR(20) NOT NULL
                    CHECK (status IN ('booked', 'in_transit', 'delivered', 'delayed', 'cancelled')),
    weight_kg       NUMERIC(10, 2) NOT NULL,
    freight_cost    NUMERIC(12, 2) NOT NULL,
    booked_at       TIMESTAMPTZ NOT NULL,
    promised_date   DATE NOT NULL,
    delivered_at    TIMESTAMPTZ
);

CREATE INDEX idx_shipments_carrier ON logistics.shipments(carrier_id);
CREATE INDEX idx_shipments_status  ON logistics.shipments(status);
CREATE INDEX idx_shipments_booked  ON logistics.shipments(booked_at);

-- ---------------------------------------------------------------------
-- finance / security: forbidden (exist only to prove the agent can't reach them)
-- ---------------------------------------------------------------------
CREATE TABLE finance.payroll (
    employee_id  SERIAL PRIMARY KEY,
    full_name    VARCHAR(100) NOT NULL,
    salary_inr   NUMERIC(12, 2) NOT NULL
);

CREATE TABLE security.api_keys (
    key_id      SERIAL PRIMARY KEY,
    service     VARCHAR(50) NOT NULL,
    secret      VARCHAR(100) NOT NULL
);
