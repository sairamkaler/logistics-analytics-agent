-- =====================================================================
-- Step 1c: Read-only role for the SQL MCP server
--
-- This is the LAST line of defence. Even if every Python check in the
-- server has a bug, this role physically cannot:
--   * write / alter / drop anything
--   * see finance.* or security.*
--   * see PII columns (email, phone, contact_email)
--   * run a query longer than 5 seconds
--
-- Run as a superuser. Password comes from psql var :ro_password
--   psql -v ro_password='...' -f 03_readonly_role.sql
-- =====================================================================

-- 1. Create the login role (idempotent)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mcp_agent_ro') THEN
        CREATE ROLE mcp_agent_ro LOGIN;
    END IF;
END
$$;

ALTER ROLE mcp_agent_ro WITH PASSWORD :'ro_password';

-- Explicitly strip every dangerous attribute
ALTER ROLE mcp_agent_ro
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS
    CONNECTION LIMIT 20;

-- 2. Session-level safety defaults (apply to every connection of this role)
ALTER ROLE mcp_agent_ro SET default_transaction_read_only = on;
ALTER ROLE mcp_agent_ro SET statement_timeout = '5s';
ALTER ROLE mcp_agent_ro SET idle_in_transaction_session_timeout = '10s';
ALTER ROLE mcp_agent_ro SET lock_timeout = '1s';
ALTER ROLE mcp_agent_ro SET search_path = logistics;

-- 3. Close the PostgreSQL default "everyone can create in public" hole
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL    ON SCHEMA public FROM mcp_agent_ro;

-- 4. Database + schema access: logistics only
GRANT CONNECT ON DATABASE logistics_db TO mcp_agent_ro;
REVOKE TEMPORARY ON DATABASE logistics_db FROM PUBLIC;   -- no temp tables

GRANT USAGE ON SCHEMA logistics TO mcp_agent_ro;
REVOKE ALL ON SCHEMA finance  FROM mcp_agent_ro;
REVOKE ALL ON SCHEMA security FROM mcp_agent_ro;

-- 5. Table access
--    Full-row SELECT where the table has no sensitive columns:
GRANT SELECT ON logistics.shipments TO mcp_agent_ro;

--    COLUMN-LEVEL grants where the table contains PII.
--    The DB itself will refuse `SELECT email FROM customers` and `SELECT *`.
GRANT SELECT (customer_id, customer_name, segment, city, signup_date)
    ON logistics.customers TO mcp_agent_ro;

GRANT SELECT (carrier_id, carrier_name, mode, country)
    ON logistics.carriers TO mcp_agent_ro;

-- 6. Stop the agent calling functions it doesn't need.
--    (Superuser-only file functions like pg_read_file are already blocked
--     for a non-superuser; the Python validator adds a denylist on top.)
REVOKE EXECUTE ON FUNCTION pg_terminate_backend(integer, bigint) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION pg_cancel_backend(integer)            FROM PUBLIC;
